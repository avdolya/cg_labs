#include <cstdint>
#include <climits>

#include <iostream>
#include <filesystem>
#include <cstdlib>
#include <string_view>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Lab 4 - Shadow mapping";

GLFWwindow* glfw_window;

} // namespace

int main(int argc, char** argv) {
	int frame_limit = 0;
	bool enable_shadows = true;
	for (int i = 1; i < argc; ++i) {
		const std::string_view argument = argv[i];
		if (argument == "--no-shadows") enable_shadows = false;
		else if (argument == "--frames" && i + 1 < argc) {
			char* end = nullptr;
			const long count = std::strtol(argv[++i], &end, 10);
			if (*end != '\0' || count < 1 || count > INT_MAX) return EXIT_FAILURE;
			frame_limit = int(count);
		} else {
			std::cerr << "Usage: " << argv[0] << " [--frames N] [--no-shadows]\n";
			return EXIT_FAILURE;
		}
	}
	int rendered_frames = 0;
	// Also find resources when launched by double-click instead of from a terminal.
	std::error_code path_error;
	const auto executable = std::filesystem::canonical(argv[0], path_error);
	if (!path_error) {
		const auto root = executable.parent_path().parent_path();
		if (std::filesystem::exists(root / "shaders")) std::filesystem::current_path(root);
	}
	int status = EXIT_SUCCESS;

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize(enable_shadows)) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	while (!glfwWindowShouldClose(glfw_window)) {
		// Fixed scene time makes finite verification runs reproducible.
		const double time = frame_limit > 0 ? 0.0 : glfwGetTime();

		glfwPollEvents();
		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();
		graphics::internal::FrameData fd = graphics::internal::prepare();
		application::update(time);
		ImGui::Render();

		application::render(fd);
		graphics::internal::submitAndPresent();
		if (++rendered_frames == frame_limit) glfwSetWindowShouldClose(glfw_window, GLFW_TRUE);
	}

	application::shutdown();
	std::cout << "Rendered " << rendered_frames << " frames\n";
err_application_init:
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}