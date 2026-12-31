// Qwen2 inference for the coding harness in C++: reads chunks into nodes and writes greedy replies without going back to Python.
#include <torch/extension.h>

#include <optional>
#include <vector>

using torch::Tensor;
using torch::indexing::Slice;
namespace F = torch::nn::functional;

struct Layer {
  Tensor qkv, qkv_bias, out, up, down, norm_in, norm_mlp;  // qkv: queries, keys and values in one matrix; up: gate and up
};

class Engine {
 public:
  Engine(Tensor embedding, Tensor norm, std::vector<std::vector<Tensor>> layers, int64_t heads, int64_t kv_heads, double eps, double theta, int64_t longest)
      : embedding_(embedding), norm_(norm), heads_(heads), kv_heads_(kv_heads), eps_(eps) {
    for (auto& w : layers) {
      TORCH_CHECK(w.size() == 7, "a layer needs 7 tensors");
      layers_.push_back({w[0], w[1], w[2], w[3], w[4], w[5], w[6]});
    }
    width_ = embedding.size(1);
    dim_ = width_ / heads;
    // Like transformers: angles in float32, then the model's own type.
    auto device = embedding.device();
    auto rate = 1.0 / torch::pow(theta, torch::arange(0, dim_, 2, torch::kInt64).to(torch::kFloat) / static_cast<double>(dim_));
    auto angle = torch::outer(torch::arange(longest, torch::kFloat), rate).to(device);
    angle = torch::cat({angle, angle}, -1);
    cos_ = angle.cos().to(embedding.dtype());
    sin_ = angle.sin().to(embedding.dtype());
  }

  // (L) ids of one chunk that starts at `begin` -> last hidden states (L, d), and keys and values (L, layers, 2, kv_heads, dim).
  std::pair<Tensor, Tensor> read(const Tensor& ids, int64_t begin) {
    torch::InferenceMode guard;
    const int64_t n = ids.size(0);
    Cache cache = fresh(n);
    auto x = body(embedding_.index_select(0, ids), torch::arange(begin, begin + n, ids.device()), cache);
    return {x, torch::stack({cache.keys, cache.values}, 1).permute({3, 0, 1, 2, 4})};  // tokens first
  }

  // Embeddings (L, d) at positions `where` after the nodes (N, layers, 2, kv_heads, dim) -> greedy ids, with `end` last if it came.
  std::vector<int64_t> write(const Tensor& x, const Tensor& where, const std::optional<Tensor>& nodes, int64_t most, int64_t end) {
    torch::InferenceMode guard;
    const int64_t before = nodes ? nodes->size(0) : 0;
    Cache cache = fresh(before + x.size(0) + most);
    if (nodes) {
      auto kv = nodes->permute({1, 2, 3, 0, 4});  // (layers, 2, kv_heads, N, dim)
      cache.keys.narrow(2, 0, before).copy_(kv.select(1, 0));
      cache.values.narrow(2, 0, before).copy_(kv.select(1, 1));
      cache.used = before;
    }
    auto next = pick(body(x, where, cache));
    auto place = where.narrow(0, where.size(0) - 1, 1) + 1;
    std::vector<int64_t> made;
    while (true) {
      made.push_back(next.item<int64_t>());
      if (made.back() == end || static_cast<int64_t>(made.size()) >= most) return made;
      next = pick(body(embedding_.index_select(0, next), place, cache));
      place = place + 1;
    }
  }

  // Logits (L, vocabulary) of one text, for the tests.
  Tensor logits(const Tensor& ids) {
    torch::InferenceMode guard;
    return F::linear(read(ids, 0).first, embedding_);
  }

 private:
  struct Cache {
    Tensor keys, values;  // (layers, kv_heads, room, dim)
    int64_t used = 0;
  };

  Cache fresh(int64_t room) {
    auto make = [&] { return torch::empty({static_cast<int64_t>(layers_.size()), kv_heads_, room, dim_}, embedding_.options()); };
    return {make(), make()};
  }

  Tensor norm(const Tensor& x, const Tensor& weight) const {
    auto y = x.to(torch::kFloat);
    return weight * (y * torch::rsqrt(y.square().mean(-1, true) + eps_)).to(x.dtype());
  }

  static Tensor turn(const Tensor& x, const Tensor& cos, const Tensor& sin) {
    auto half = x.chunk(2, -1);
    return x * cos + torch::cat({-half[1], half[0]}, -1) * sin;
  }

  Tensor pick(const Tensor& x) const { return F::linear(x.narrow(0, x.size(0) - 1, 1), embedding_).argmax(-1); }

  Tensor body(Tensor x, const Tensor& where, Cache& cache) {
    const int64_t n = x.size(0), group = heads_ / kv_heads_, total = cache.used + n;
    auto cos = cos_.index_select(0, where).unsqueeze(1), sin = sin_.index_select(0, where).unsqueeze(1);
    Tensor mask;
    if (n > 1 && cache.used) mask = torch::ones({n, total}, torch::TensorOptions(torch::kBool).device(x.device())).tril(cache.used);
    for (size_t i = 0; i < layers_.size(); i++) {
      const Layer& w = layers_[i];
      auto parts = F::linear(norm(x, w.norm_in), w.qkv, w.qkv_bias).view({n, heads_ + 2 * kv_heads_, dim_});
      auto turned = turn(parts.narrow(1, 0, heads_ + kv_heads_), cos, sin);  // queries and keys at once
      auto q = turned.narrow(1, 0, heads_), k = turned.narrow(1, heads_, kv_heads_), v = parts.narrow(1, heads_ + kv_heads_, kv_heads_);
      auto keys = cache.keys.select(0, i), values = cache.values.select(0, i);
      keys.narrow(1, cache.used, n).copy_(k.transpose(0, 1));
      values.narrow(1, cache.used, n).copy_(v.transpose(0, 1));
      keys = keys.narrow(1, 0, total);
      values = values.narrow(1, 0, total);
      Tensor seen;
      if (n == 1) {
        // The heads that share keys ask as if they were several words, so nothing has to be copied per head.
        seen = torch::scaled_dot_product_attention(q.reshape({kv_heads_, group, dim_}).unsqueeze(1), keys.unsqueeze(1), values.unsqueeze(1));
      } else {
        auto each = [&](const Tensor& t) { return t.unsqueeze(1).expand({kv_heads_, group, total, dim_}).reshape({1, heads_, total, dim_}); };
        std::optional<Tensor> hide;
        if (mask.defined()) hide = mask;
        seen = torch::scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), each(keys), each(values), hide, 0.0, !hide.has_value()).squeeze(0).transpose(0, 1);
      }
      x = x + F::linear(seen.reshape({n, width_}), w.out);
      auto gate = F::linear(norm(x, w.norm_mlp), w.up).chunk(2, -1);
      x = x + F::linear(torch::silu(gate[0]) * gate[1], w.down);
    }
    cache.used = total;
    return norm(x, norm_);
  }

  Tensor embedding_, norm_, cos_, sin_;
  std::vector<Layer> layers_;
  int64_t heads_, kv_heads_, width_, dim_;
  double eps_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  py::class_<Engine>(m, "Engine")
      .def(py::init<Tensor, Tensor, std::vector<std::vector<Tensor>>, int64_t, int64_t, double, double, int64_t>())
      .def("read", &Engine::read, py::call_guard<py::gil_scoped_release>())
      .def("write", &Engine::write, py::call_guard<py::gil_scoped_release>())
      .def("logits", &Engine::logits, py::call_guard<py::gil_scoped_release>());
}
