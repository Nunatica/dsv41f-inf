#include "fit-export.h"
#include "llama.h"
#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char ** argv) {
    try {
        std::string model, output; bool dry_run = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--dry-run") dry_run = true;
            else if ((arg == "--model" || arg == "--output") && i + 1 < argc) {
                (arg == "--model" ? model : output) = argv[++i];
            } else { std::fprintf(stderr, "Usage: %s --model INPUT.gguf --output OUTPUT.gguf [--dry-run]\n", argv[0]); return 2; }
        }
        if (model.empty() || output.empty()) { std::fprintf(stderr, "--model and --output are required\n"); return 2; }
        // Avoid dumping tokenizer byte strings and two copies of all GGUF
        // metadata. Export progress and fit plans have their own concise logs.
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
        }, nullptr);
        dsv4f_export_fit(model, output, dry_run); return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "[dsv4f-export] %s\n", error.what()); return 1;
    }
}
