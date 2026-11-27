#version 450 core

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;

layout(location = 2) in vec2 in_uv;
layout(set = 0, binding = 1) uniform sampler2D albedo_texture;

layout(set = 0, binding = 2) uniform sampler2DShadow shadow_map; // Карта теней с аппаратным сравнением глубины.

layout(location = 0) out vec4 out_color;

layout(std140, set = 0, binding = 0) uniform GlobalUniforms {
	mat4 view_projection;
	mat4 model;
	vec4 camera_position;
	vec4 ambient;
	vec4 light_direction;
	vec4 light_color;
	vec4 albedo;
	mat4 light_view_projection;
	vec4 shadow_parameters;
	vec4 specular;
} global_uniforms;

// ПРОВЕРКА ТЕНИ: возвращаю 1 для освещённой точки и 0 для затенённой.
float visibility() {
	if (global_uniforms.shadow_parameters.x < 0.5) return 1.0; // Тени выключены в интерфейсе.
	vec4 clip = global_uniforms.light_view_projection * vec4(in_world_position, 1.0); // Перевожу точку из мировых координат в пространство света.
	vec3 projected = clip.xyz / clip.w; // Получаю координаты после проекции.
	vec2 uv = projected.xy * 0.5 + 0.5; // Перевожу координаты выборки из [-1, 1] в [0, 1].
	// Глубина уже в [0, 1]. За пределами области карты считаю точку освещённой.
	if (projected.z <= 0.0 || projected.z >= 1.0 ||
	    any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1)))) return 1.0;
	return texture(shadow_map, vec3(uv, projected.z)); // Сравниваю глубину точки с сохранённой глубиной карты.
}

void main() {
	vec3 texel = global_uniforms.shadow_parameters.y > 0.5
		? texture(albedo_texture, in_uv).rgb : vec3(1.0);
	vec3 albedo = texel * global_uniforms.albedo.rgb;
	vec3 specular_color = global_uniforms.specular.rgb;
	float shininess = global_uniforms.specular.w;

	vec3 N = normalize(in_world_normal);                                              // where the surface faces
	vec3 L = normalize(-global_uniforms.light_direction.xyz);                         // towards the light
	vec3 V = normalize(global_uniforms.camera_position.xyz - in_world_position);      // towards the camera
	vec3 H = normalize(L + V);                                                        // halfway vector

	vec3 ambient = global_uniforms.ambient.rgb * global_uniforms.ambient.w * albedo;
	vec3 diffuse = albedo * max(dot(N, L), 0.0);
	vec3 specular = specular_color * pow(max(dot(N, H), 0.0), shininess);
	vec3 light = global_uniforms.light_color.rgb * global_uniforms.light_color.w;

	// В тени отключаю прямое освещение; фоновое освещение ambient сохраняется.
	out_color = vec4(ambient + visibility() * light * (diffuse + specular), 1);
}