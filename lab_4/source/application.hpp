#pragma once

#include "graphics_internal.hpp"

namespace application {

bool initialize(bool enable_shadows = true);
void shutdown();

void update(double time);
void render(const graphics::internal::FrameData& fd);

} // namespace application