struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    // 回転（model行列）を適用し、次に視点（view_proj行列）を適用
    let world_pos = uniforms.model * vec4<f32>(model.position, 1.0);
    out.clip_position = uniforms.view_proj * world_pos;

    // 法線も回転させる（平行移動がないのでmodelをそのまま使用可能）
    let world_normal = normalize((uniforms.model * vec4<f32>(model.normal, 0.0)).xyz);
    
    // 簡易的な平行光源（Lambert反射）
    let light_dir = normalize(vec3<f32>(1.0, 1.0, 1.0));
    let diff = max(dot(world_normal, light_dir), 0.2);
    
    // 海の色 (深みのある青)
    let base_color = vec3<f32>(0.1, 0.3, 0.8);
    out.color = base_color * diff + world_normal * 0.1; 
    
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
