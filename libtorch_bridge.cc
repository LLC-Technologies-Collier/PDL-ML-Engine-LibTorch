#include "libtorch_bridge.h"
#include <torch/script.h>
#include <torch/torch.h>
#include <cstring>
#include <memory>
#include <vector>

struct pdl_torch_mod {
  torch::jit::script::Module module;
  torch::Device device{torch::kCPU};
};

static void set_err(char* buf, size_t len, const char* msg) {
  if (buf && len > 0) { std::strncpy(buf, msg, len - 1); buf[len - 1] = '\0'; }
}

extern "C" {
int pdl_torch_has_cuda(void) { return torch::cuda::is_available() ? 1 : 0; }

pdl_torch_mod* pdl_torch_load(const char* pt_path, int use_cuda, char* errbuf, size_t errlen) {
  try {
    auto m = std::make_unique<pdl_torch_mod>();
    m->device = (use_cuda && torch::cuda::is_available()) ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    m->module = torch::jit::load(pt_path, m->device);
    m->module.eval();
    return m.release();
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, e.what());
    return nullptr;
  }
}

void pdl_torch_free(pdl_torch_mod* mod) { delete mod; }
void pdl_torch_free_buf(float* buf) { delete[] buf; }

int pdl_torch_forward_f32(pdl_torch_mod* mod, const float* in_data, const int64_t* dims, int ndims, float** out_data, size_t* out_nelem, char* errbuf, size_t errlen) {
  try {
    torch::NoGradGuard no_grad;
    std::vector<int64_t> shape(dims, dims + ndims);
    auto t = torch::from_blob(const_cast<float*>(in_data), shape, torch::kFloat32).to(mod->device);
    auto out = mod->module.forward({t}).toTensor().to(torch::kCPU).contiguous();
    size_t n = static_cast<size_t>(out.numel());
    float* buf = new float[n];
    std::memcpy(buf, out.data_ptr<float>(), n * sizeof(float));
    *out_data = buf;
    *out_nelem = n;
    return 0;
  } catch (const std::exception& e) {
    set_err(errbuf, errlen, e.what());
    return -1;
  }
}
}
