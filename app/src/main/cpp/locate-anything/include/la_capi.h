#ifndef LA_CAPI_H
#define LA_CAPI_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct la_ctx la_ctx;
int      la_capi_abi_version(void);
la_ctx*  la_capi_load(const char* gguf_path, int n_threads);   /* NULL on failure */
void     la_capi_free(la_ctx* ctx);                            /* safe on NULL */
/* Detection; returns malloc'd JSON (free via la_capi_free_string), NULL on error.
   mode: 0=hybrid, 1=slow, 2=fast. */
char*    la_capi_locate_path  (la_ctx* ctx, const char* image_path, const char* prompt, int mode);
char*    la_capi_locate_buffer(la_ctx* ctx, const unsigned char* bytes, size_t len, const char* prompt, int mode);
/* Accessors over the LAST locate_* result (for purego consumers). */
int      la_capi_get_n_detections(la_ctx* ctx);
int      la_capi_get_detection_box(la_ctx* ctx, int i, float out_xyxy[4]);    /* 0 ok, -1 bad index */
int      la_capi_get_detection_label(la_ctx* ctx, int i, char* buf, int buf_size); /* returns required size incl NUL; two-call sizing */
void        la_capi_free_string(char* s);
const char* la_capi_last_error(la_ctx* ctx);                   /* owned by ctx, "" if none */

/* ---- Find It additions ---- */
/* Raw HWC RGB uint8 pixels, w*h*3 bytes. Same result format as locate_buffer. */
char*    la_capi_locate_rgb(la_ctx* ctx, const unsigned char* rgb, int w, int h, const char* prompt, int mode);
/* Run control (process-wide). reset before a run; request_abort from any thread. */
void     la_capi_control_reset(void);
void     la_capi_request_abort(void);
int      la_capi_aborted(void);
int      la_capi_stage(void);   /* 0 idle, 1 preprocess, 2 vision, 3 project, 4 prefill, 5 decode, 6 done */
/* Boxes decoded so far in the current/last run (malloc'd JSON, free via la_capi_free_string). */
char*    la_capi_partial_json(la_ctx* ctx);
/* Where the time went in the last run + model-load facts (malloc'd JSON). */
char*    la_capi_stats_json(void);
/* Per-op timing of the vision/project/prefill graphs (slower; off by default). */
void     la_capi_set_profile(int on);
#ifdef __cplusplus
}
#endif
#endif
