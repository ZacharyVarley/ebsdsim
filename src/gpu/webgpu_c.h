/* Declarations for the native backend (types, enums, proc typedefs). Functions are resolved
 * from the wgpu-native shared library at run time, never linked. */
#if __has_include(<webgpu/webgpu.h>)
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#else /* as conda-forge installs them */
#include <webgpu.h>
#include <wgpu.h>
#endif
