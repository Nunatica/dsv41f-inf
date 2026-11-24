#pragma once
struct gguf_context;
// Add engine aliases to in-memory metadata; never modify a GGUF file/payload.
void dsv4f_native_metadata(gguf_context * ctx);
// Exported models already contain normalized engine metadata and packed experts.
bool dsv4f_exported_metadata(const gguf_context * ctx);
