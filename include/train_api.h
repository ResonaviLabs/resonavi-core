#pragma once
#include <stdint.h>
#ifdef RVT_BUILD_DLL
#define RVT_API __declspec(dllexport)
#else
#define RVT_API __declspec(dllimport)
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct RvtResultV1 {
    int32_t batch,steps,resumed_from,scale_start,scale_next,scale_retries;
    double mean_ms,clips_per_sec,last_g_loss,last_d_loss;
} RvtResultV1;
// Blocking call, one job at a time. All strings use UTF-8. Supply CLI flag
// and value pairs only (no executable name). Caller retains its buffers.
// Each workspace contains work/init.bin, work/mbclips/ etc. Paths are trusted.
// Returns 0 on success, 1 on failure with a nul-terminated diagnostic.
RVT_API int rvt_train_v1(const char* workspace_utf8,int argc,const char*const* argv,
                         RvtResultV1* out,char* error,uint32_t error_bytes);
#ifdef __cplusplus
}
#endif
