// For every model version: does the engine offer its final latent, and does the model decode without a VAE?
#include "model.h"
#include "pipeline/diffusion_engine.h"
#include "pipeline/generation.h"
#include <cstdio>
int main() {
    int bad = 0;
    for (int v = 0; v < VERSION_COUNT; ++v) {
        const auto version = static_cast<SDVersion>(v);
        const auto* traits = find_model_traits(version);
        StableDiffusionGGML sd;
        sd.version    = version;
        const bool ok = sd::pipeline::supports_latent_output(&sd);
        const bool no = !traits || traits->fake_vae || traits->supports_video_generation || version == VERSION_PID ||
                        version == VERSION_QWEN_IMAGE_LAYERED || version == VERSION_P_H3_IMAGE;
        printf("%-28s latent=%d fake_vae=%d video=%d\n", sd_version_name(version), ok, traits ? traits->fake_vae : -1, traits ? traits->supports_video_generation : -1);
        bad += ok == no;
    }
    StableDiffusionGGML sd;
    sd.version = VERSION_FLUX2_KLEIN;
    bad += !sd::pipeline::supports_latent_output(&sd);
    sd.animatediff_num_frames = 16;
    bad += sd::pipeline::supports_latent_output(&sd);
    printf("bad=%d\n", bad);
    return bad != 0;
}
