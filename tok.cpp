// The real tokenize() of both LLM conditioners with the embedded Qwen tokenizer. argv: files, one prompt per file.
#include "conditioning/conditioner.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>
struct Llm {
    SDVersion version;
    std::shared_ptr<Tokenizer> tokenizer = std::make_shared<Qwen2Tokenizer>();
#include "llm.inc"
};
struct Ltx {
    static constexpr int64_t kMinLength = 0;
    std::shared_ptr<Tokenizer> tokenizer = std::make_shared<Qwen2Tokenizer>();
#include "ltx.inc"
};
int main(int argc, char** argv) {
    const std::pair<const char*, SDVersion> models[] = {
        {"z-image", VERSION_Z_IMAGE}, {"z-image-l2p", VERSION_Z_IMAGE_L2P}, {"flux.2-dev", VERSION_FLUX2}, {"flux.2-klein", VERSION_FLUX2_KLEIN}, {"flux.3-klein", VERSION_FLUX3},
        {"qwen-image", VERSION_QWEN_IMAGE}, {"qwen-image-layered", VERSION_QWEN_IMAGE_LAYERED}, {"qwen-image-2.1", VERSION_QWEN_IMAGE_2_1}, {"krea-2", VERSION_KREA2}, {"mage-flow", VERSION_MAGE_FLOW},
        {"hunyuan-video", VERSION_HUNYUAN_VIDEO}, {"boogu", VERSION_BOOGU_IMAGE}, {"longcat", VERSION_LONGCAT}, {"ernie", VERSION_ERNIE_IMAGE}, {"lens", VERSION_LENS}, {"sefi", VERSION_SEFI_IMAGE},
        {"ovis", VERSION_OVIS_IMAGE}, {"pid", VERSION_PID}, {"iris", VERSION_IRIS}, {"ltx", VERSION_LTXAV}};
    const std::string prefix = "<|im_start|>user\n", suffix = "<|im_end|>\n<|im_start|>assistant\n";
    for (auto& [name, version] : models) {
        for (int i = 1; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            std::string text((std::istreambuf_iterator<char>(f)), {});
            std::pair<int, int> range{(int)prefix.size(), (int)(prefix.size() + text.size())};
            auto r = version == VERSION_LTXAV ? Ltx{}.tokenize(prefix + text + suffix, range) : Llm{version}.tokenize(prefix + text + suffix, range);
            std::printf("%s\t%d\t", name, i - 1);
            for (size_t j = 0; j < std::get<0>(r).size(); ++j) std::printf("%d@%.8g ", std::get<0>(r)[j], std::get<1>(r)[j]);
            std::puts("");
        }
    }
}
