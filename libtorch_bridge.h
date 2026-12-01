#ifndef PDL_LIBTORCH_BRIDGE_H
#define PDL_LIBTORCH_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct pdl_torch_mod pdl_torch_mod;
pdl_torch_mod* pdl_torch_load(const char* pt_path, int use_cuda, char* errbuf, size_t errlen);
void           pdl_torch_free(pdl_torch_mod* mod);
int            pdl_torch_forward_f32(pdl_torch_mod* mod, const float* in_data, const int64_t* dims, int ndims, float** out_data, size_t* out_nelem, char* errbuf, size_t errlen);
void           pdl_torch_free_buf(float* buf);
int            pdl_torch_has_cuda(void);
#ifdef __cplusplus
}
#endif
#endif
