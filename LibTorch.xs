#define PERL_NO_GET_CONTEXT
#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include "libtorch_bridge.h"

MODULE = PDL::ML::Engine::LibTorch  PACKAGE = PDL::ML::Engine::LibTorch

int
has_cuda()
  CODE:
    RETVAL = pdl_torch_has_cuda();
  OUTPUT:
    RETVAL

IV
_xs_load(const char* path, int use_cuda)
  CODE:
    char err[512] = {0};
    pdl_torch_mod* m = pdl_torch_load(path, use_cuda, err, sizeof(err));
    if (!m) croak("PDL::ML::Engine::LibTorch: %s", err[0] ? err : "load failed");
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_xs_free(IV ptr)
  CODE:
    if (ptr) pdl_torch_free(INT2PTR(pdl_torch_mod*, ptr));
