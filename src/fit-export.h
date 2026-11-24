#pragma once
#include <string>

// Export the same native plan as RAM_FIT, one tensor at a time. A dry run
// performs metadata planning only and never creates the destination directory.
void dsv4f_export_fit(const std::string & model_path, const std::string & output_path, bool dry_run);
