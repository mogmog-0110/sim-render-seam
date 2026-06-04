// gpu_sim_seam — sim×描画の継ぎ目 GPU 版デモ (#21b)
//
// 「提示メッシュ MV」の効果を **実 GPU パイプライン**で見せる headless デモ。
// CPU 実験室 (TestSimRenderSeam, DeferredPipeline.prevMesh) を GPU 部品へ移植:
//   GeometryPass3D(#20a, depth/normal/objectId)
//     → fullscreen shade (normal+objectId → lambert color)
//     → MotionVectorPass.drawMeshDeforming(#21a, prevPosition 別ストリームで velocity)
//     → TAAEffect(#3, velocity reproject で履歴ブレンド)
//
// シーン: 正弦波で変形する布グリッド + 回転バー (どちらも CPU でアニメした頂点を
//         world=identity の drawMeshDeforming へ。motion は全部「頂点が動いた分」)。
//
// 提示モード A/B/C を切り替えて各々を蓄積し PNG 保存 + ゴースト指標を出す:
//   A 最新値        : velocity=0 (MV 無し)              → 履歴が動きに追従できず ボケ/ジャダ
//   B 補間+tick MV  : velocity を sim tick 間 (4 フレーム分) で計算 → 過大 MV で ゴースト
//   C 補間+提示 MV  : velocity を 1 提示フレーム分で計算      → MV と実移動が一致 → クリーン
//
// 検証: 各モードの最終 TAA 出力 vs その時刻の素の色 の平均絶対差 (= 残ゴースト)。
//       C が最小になれば「提示 MV」の優位が GPU 経路でも再現できている。実機スクショは
//       evidence/gpu_sim_seam_{A,B,C}.png。
//
// ハードウェア DX11 が無い環境では SKIP (exit 0)。

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <cstring>
#include <string_view>
#include <vector>

#include <d3d11.h>
#include <d3dcompiler.h>
#include <DirectXPackedVector.h>
#include <wrl/client.h>

#include <sgc/math/Mat4.hpp>
#include <sgc/math/Vec3.hpp>

#include <mitiru/gfx/dx11/Dx11SwapChain.hpp>
#include <mitiru/platform/win32/Win32Window.hpp>
#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/GeometryPass3D.hpp>
#include <mitiru/render/GlmBridge.hpp>
#include <mitiru/render/GltfLoader.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/MeshNormalizer.hpp>
#include <mitiru/render/MotionVectorPass.hpp>
#include <mitiru/render/SaveScreenshotPng.hpp>
#include <mitiru/render/TAAEffect.hpp>
#include <mitiru/render/Vertex3D.hpp>

#include "VmdPlayer.hpp"

#pragma comment(lib, "d3dcompiler.lib")

using Microsoft::WRL::ComPtr;
using mitiru::render::Vertex3D;

namespace
{
constexpr int kW = 1000, kH = 1000;
constexpr int kFrames = 48;     // 蓄積フレーム数
constexpr float kDt = 1.0f / 60.0f;
constexpr int kTickSpan = 4;    // sim tick = 4 提示フレーム (mode B の過大 MV を作る)
constexpr float kFixedDtSim = kTickSpan * kDt; // インタラクティブ版の sim 固定ステップ (1/15s)

constexpr int kGrid = 32;       // 布グリッド解像度 (頂点 = (kGrid+1)^2)

// ── 正弦波で変形する布グリッド頂点を時刻 t で生成 (位置 + 解析法線) ──
void genGrid(float t, std::vector<Vertex3D>& out)
{
	out.clear();
	const float amp = 0.22f, freq = 5.0f, speed = 5.0f;
	for (int j = 0; j <= kGrid; ++j)
	{
		for (int i = 0; i <= kGrid; ++i)
		{
			const float u = static_cast<float>(i) / kGrid;  // 0..1
			const float v = static_cast<float>(j) / kGrid;
			const float x = (u - 0.5f) * 2.2f;
			const float y = (v - 0.5f) * 2.2f;
			const float phase = freq * x + speed * t;
			const float z = amp * std::sin(phase);
			const float dzdx = amp * freq * std::cos(phase);
			sgc::Vec3f n{-dzdx, 0.0f, 1.0f};
			const float inv = 1.0f / std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
			out.push_back(Vertex3D{{x, y, z - 0.4f}, {n.x * inv, n.y * inv, n.z * inv}});
		}
	}
}

void genGridIndices(std::vector<std::uint32_t>& idx)
{
	idx.clear();
	for (int j = 0; j < kGrid; ++j)
	{
		for (int i = 0; i < kGrid; ++i)
		{
			const std::uint32_t a = static_cast<std::uint32_t>(j * (kGrid + 1) + i);
			const std::uint32_t b = a + 1;
			const std::uint32_t c = a + (kGrid + 1);
			const std::uint32_t d = c + 1;
			idx.insert(idx.end(), {a, c, b, b, c, d});
		}
	}
}

// ── 回転バー (細い箱) を角度 angle で生成 ──
void genBar(float angle, std::vector<Vertex3D>& out, std::vector<std::uint32_t>& idx)
{
	const float hw = 0.7f, hh = 0.12f, hd = 0.12f;  // 半サイズ
	const float ca = std::cos(angle), sa = std::sin(angle);
	auto rot = [&](float x, float y, float z) -> sgc::Vec3f {
		return {ca * x - sa * y, sa * x + ca * y, z + 0.5f};  // Z 回転 + 手前へ
	};
	const float sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1};
	const float sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
	const float sz[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
	std::array<sgc::Vec3f, 8> c;
	for (int k = 0; k < 8; ++k) { c[k] = rot(sx[k] * hw, sy[k] * hh, sz[k] * hd); }
	// 6 面 (各 2 三角形)。面法線は粗くてよい (shade は lambert)。
	const int faces[6][4] = {
		{0, 1, 2, 3}, {5, 4, 7, 6}, {4, 0, 3, 7}, {1, 5, 6, 2}, {3, 2, 6, 7}, {4, 5, 1, 0}};
	out.clear(); idx.clear();
	for (auto& f : faces)
	{
		const sgc::Vec3f e1{c[f[1]].x - c[f[0]].x, c[f[1]].y - c[f[0]].y, c[f[1]].z - c[f[0]].z};
		const sgc::Vec3f e2{c[f[3]].x - c[f[0]].x, c[f[3]].y - c[f[0]].y, c[f[3]].z - c[f[0]].z};
		sgc::Vec3f n{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
		const float inv = 1.0f / (std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z) + 1e-6f);
		n = {n.x * inv, n.y * inv, n.z * inv};
		const std::uint32_t base = static_cast<std::uint32_t>(out.size());
		for (int k = 0; k < 4; ++k) { out.push_back(Vertex3D{c[f[k]], n}); }
		idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
	}
}

ComPtr<ID3D11Buffer> makeVB(ID3D11Device* dev, const std::vector<Vertex3D>& v)
{
	D3D11_BUFFER_DESC d = {};
	d.ByteWidth = static_cast<UINT>(v.size() * sizeof(Vertex3D));
	d.Usage = D3D11_USAGE_IMMUTABLE; d.BindFlags = D3D11_BIND_VERTEX_BUFFER;
	D3D11_SUBRESOURCE_DATA s = {}; s.pSysMem = v.data();
	ComPtr<ID3D11Buffer> b; dev->CreateBuffer(&d, &s, b.GetAddressOf());
	return b;
}
ComPtr<ID3D11Buffer> makeIB(ID3D11Device* dev, const std::vector<std::uint32_t>& v)
{
	D3D11_BUFFER_DESC d = {};
	d.ByteWidth = static_cast<UINT>(v.size() * sizeof(std::uint32_t));
	d.Usage = D3D11_USAGE_IMMUTABLE; d.BindFlags = D3D11_BIND_INDEX_BUFFER;
	D3D11_SUBRESOURCE_DATA s = {}; s.pSysMem = v.data();
	ComPtr<ID3D11Buffer> b; dev->CreateBuffer(&d, &s, b.GetAddressOf());
	return b;
}

// ── shade パス: GeometryPass3D の normal+objectId → lambert color (RGBA16F) ──
constexpr std::string_view SHADE_VS = R"hlsl(
struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
VSOut VSMain(uint id : SV_VertexID)
{
    VSOut o;
    o.uv  = float2((id << 1) & 2, id & 2);
    o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
)hlsl";
constexpr std::string_view SHADE_PS = R"hlsl(
Texture2D<float4> Normal   : register(t0);
Texture2D<uint>   ObjectId : register(t1);
Texture2D<float>  Depth    : register(t2);
SamplerState PointClamp : register(s0);
float4 PSMain(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET
{
    // R32_UINT は Sample 不可 → ピクセル座標で Load する。
    uint id = ObjectId.Load(int3((int)pos.x, (int)pos.y, 0));
    if (id == 0) { return float4(0.04, 0.05, 0.08, 1); }   // 背景
    float3 N = normalize(Normal.SampleLevel(PointClamp, uv, 0).xyz);
    float3 L = normalize(float3(0.35, 0.5, 0.8));
    float ndl = saturate(dot(N, L)) * 0.85 + 0.15;
    float3 albedo = (id == 1) ? float3(0.30, 0.55, 0.95)   // 布
                              : float3(0.95, 0.62, 0.25);   // バー
    // 高周波ディテール: depth 由来の縞（物体表面に張り付いて動く模様）。
    // 平坦な lambert だけだと TAA の近傍クランプが MV 誤差をほぼ隠してしまうため、
    // クランプが救えない高コントラスト模様を注入して「現場で痛い条件」を再現する。
    float d = Depth.SampleLevel(PointClamp, uv, 0);
    float stripe = step(0.5, frac(d * 600.0)) * 0.55 + 0.45;
    return float4(albedo * ndl * stripe, 1);
}
)hlsl";

struct RT
{
	ComPtr<ID3D11Texture2D> tex; ComPtr<ID3D11ShaderResourceView> srv; ComPtr<ID3D11RenderTargetView> rtv;
};
RT makeRT(ID3D11Device* dev, DXGI_FORMAT fmt)
{
	RT rt;
	D3D11_TEXTURE2D_DESC d = {};
	d.Width = kW; d.Height = kH; d.MipLevels = 1; d.ArraySize = 1; d.Format = fmt;
	d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_DEFAULT;
	d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
	dev->CreateTexture2D(&d, nullptr, rt.tex.GetAddressOf());
	dev->CreateShaderResourceView(rt.tex.Get(), nullptr, rt.srv.GetAddressOf());
	dev->CreateRenderTargetView(rt.tex.Get(), nullptr, rt.rtv.GetAddressOf());
	return rt;
}

ComPtr<ID3D11VertexShader> compileVS(ID3D11Device* d, std::string_view s)
{
	ComPtr<ID3DBlob> b, e;
	if (FAILED(D3DCompile(s.data(), s.size(), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0,
	                      b.GetAddressOf(), e.GetAddressOf())))
	{
		std::printf("shade VS compile failed: %s\n", e ? static_cast<const char*>(e->GetBufferPointer()) : "?");
		return {};
	}
	ComPtr<ID3D11VertexShader> vs; d->CreateVertexShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, vs.GetAddressOf());
	return vs;
}
ComPtr<ID3D11PixelShader> compilePS(ID3D11Device* d, std::string_view s)
{
	ComPtr<ID3DBlob> b, e;
	if (FAILED(D3DCompile(s.data(), s.size(), nullptr, nullptr, nullptr, "PSMain", "ps_5_0", 0, 0,
	                      b.GetAddressOf(), e.GetAddressOf())))
	{
		std::printf("shade PS compile failed: %s\n", e ? static_cast<const char*>(e->GetBufferPointer()) : "?");
		return {};
	}
	ComPtr<ID3D11PixelShader> ps; d->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, ps.GetAddressOf());
	return ps;
}

// RGBA16F RT → RGBA8 ベクタ (PNG 用)。
std::vector<std::uint8_t> readbackRGBA8(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex)
{
	D3D11_TEXTURE2D_DESC td = {}; tex->GetDesc(&td);
	td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
	ComPtr<ID3D11Texture2D> staging; dev->CreateTexture2D(&td, nullptr, staging.GetAddressOf());
	ctx->CopyResource(staging.Get(), tex);
	std::vector<std::uint8_t> out(static_cast<std::size_t>(kW) * kH * 4, 0);
	D3D11_MAPPED_SUBRESOURCE m = {};
	if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) { return out; }
	for (int y = 0; y < kH; ++y)
	{
		const auto* row = reinterpret_cast<const std::uint8_t*>(m.pData) + y * m.RowPitch;
		const auto* px = reinterpret_cast<const DirectX::PackedVector::HALF*>(row);
		for (int x = 0; x < kW; ++x)
		{
			for (int c = 0; c < 4; ++c)
			{
				float f = DirectX::PackedVector::XMConvertHalfToFloat(px[x * 4 + c]);
				if (f < 0) f = 0; if (f > 1) f = 1;
				out[(static_cast<std::size_t>(y) * kW + x) * 4 + c] =
					static_cast<std::uint8_t>(f * 255.0f + 0.5f);
			}
		}
	}
	ctx->Unmap(staging.Get(), 0);
	return out;
}

// バックバッファ (RGBA8) 用 readback — 合成後の「画面に出たそのもの」を撮る。
std::vector<std::uint8_t> readbackBackbuffer(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                                             ID3D11Texture2D* tex)
{
	D3D11_TEXTURE2D_DESC td = {}; tex->GetDesc(&td);
	std::vector<std::uint8_t> out(static_cast<std::size_t>(kW) * kH * 4, 0);
	// swapchain は MSAA の場合があるので、まず single-sample へ resolve してから staging へ。
	ID3D11Texture2D* src = tex;
	ComPtr<ID3D11Texture2D> resolved;
	if (td.SampleDesc.Count > 1)
	{
		D3D11_TEXTURE2D_DESC rd = td;
		rd.SampleDesc = {1, 0}; rd.BindFlags = 0; rd.MiscFlags = 0; rd.Usage = D3D11_USAGE_DEFAULT;
		if (FAILED(dev->CreateTexture2D(&rd, nullptr, resolved.GetAddressOf())) || !resolved)
		{
			std::printf("readbackBackbuffer: resolve tex create failed\n");
			return out;
		}
		ctx->ResolveSubresource(resolved.Get(), 0, tex, 0, td.Format);
		src = resolved.Get();
	}
	td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
	td.MiscFlags = 0; td.SampleDesc = {1, 0};
	ComPtr<ID3D11Texture2D> staging;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, staging.GetAddressOf())) || !staging)
	{
		std::printf("readbackBackbuffer: staging create failed\n");
		return out;
	}
	ctx->CopyResource(staging.Get(), src);
	D3D11_MAPPED_SUBRESOURCE m = {};
	if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) { return out; }
	for (int y = 0; y < kH; ++y)
	{
		const auto* row = reinterpret_cast<const std::uint8_t*>(m.pData) + y * m.RowPitch;
		std::memcpy(out.data() + static_cast<std::size_t>(y) * kW * 4, row,
		            static_cast<std::size_t>(kW) * 4);
	}
	ctx->Unmap(staging.Get(), 0);
	for (std::size_t i = 0; i + 3 < out.size(); i += 4) { out[i + 3] = 255; }
	return out;
}

// 物体画素 (= sharp 色が背景でない) だけで TAA 出力 vs sharp の平均絶対差を測る。
// 静止背景を除外して残ゴーストを物体内部に集中させる (研究の eroded-interior 指標に対応)。
/// @brief シマー: TAA 出力の frame 間差分（物体画素）。MV 誤差は静止画のゴーストでなく
///        動画の「ちらつき・這い」として現れるため、時間方向の不安定を直接測る。
///        提示ジオメトリが同一の B/C 間では、運動由来の正当な変化は共通なので
///        差分の差 = MV 起因のシマーとして比較できる。
/// @brief アーティファクト・シマー: (TAA−クリーン) 残差場の frame 間変化（物体画素）。
///        TAA 出力の生差分は正当な運動に支配されるため、クリーン側にも共通に含まれる
///        運動成分を残差化で相殺し、MV 起因の揺れだけを取り出す。
double artifactShimmer(const std::vector<std::uint8_t>& curTaa, const std::vector<std::uint8_t>& curClean,
                       const std::vector<std::uint8_t>& prevTaa, const std::vector<std::uint8_t>& prevClean)
{
	if (curTaa.size() != curClean.size() || curTaa.size() != prevTaa.size()
	    || curTaa.size() != prevClean.size() || curTaa.empty()) { return -1.0; }
	double s = 0; std::size_t n = 0;
	for (std::size_t p = 0; p < curClean.size(); p += 4)
	{
		const int lum = curClean[p] + curClean[p + 1] + curClean[p + 2];
		if (lum < 60) { continue; }
		for (int c = 0; c < 3; ++c)
		{
			const int artCur = int(curTaa[p + c]) - int(curClean[p + c]);
			const int artPrev = int(prevTaa[p + c]) - int(prevClean[p + c]);
			s += std::abs(artCur - artPrev);
		}
		n += 3;
	}
	return n ? s / static_cast<double>(n) : 0.0;
}

double objectGhost(const std::vector<std::uint8_t>& taa, const std::vector<std::uint8_t>& sharp)
{
	if (taa.size() != sharp.size() || sharp.empty()) { return -1.0; }
	double s = 0; std::size_t n = 0;
	for (std::size_t p = 0; p < sharp.size(); p += 4)
	{
		// 背景 (0.04,0.05,0.08)*255 ≒ (10,13,20)。明るさ闾値で物体判定。
		const int lum = sharp[p] + sharp[p + 1] + sharp[p + 2];
		if (lum < 60) { continue; }  // 背景はスキップ
		for (int c = 0; c < 3; ++c) { s += std::abs(int(taa[p + c]) - int(sharp[p + c])); }
		n += 3;
	}
	return n ? s / static_cast<double>(n) : 0.0;
}

enum class Mode { Latest, InterpTickMv, InterpPresentedMv };
const char* modeName(Mode m)
{
	return m == Mode::Latest ? "A" : (m == Mode::InterpTickMv ? "B" : "C");
}
}  // namespace

int runBatch()
{
	ComPtr<ID3D11Device> dev; ComPtr<ID3D11DeviceContext> ctx;
	D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
	D3D_FEATURE_LEVEL got;
	if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2,
	                             D3D11_SDK_VERSION, dev.GetAddressOf(), &got, ctx.GetAddressOf())))
	{
		std::printf("gpu_sim_seam: no DX11 hardware — SKIP\n");
		return 0;
	}

	namespace mr = mitiru::render;
	mr::Camera3D cam;
	cam.setPosition({0.0f, 0.0f, 3.4f});
	cam.setTarget({0.0f, 0.0f, 0.0f});
	cam.setFov(1.0f);
	cam.setAspectRatio(1.0f);

	// shade パス資源。
	ComPtr<ID3D11VertexShader> shadeVs = compileVS(dev.Get(), SHADE_VS);
	ComPtr<ID3D11PixelShader>  shadePs = compilePS(dev.Get(), SHADE_PS);
	D3D11_SAMPLER_DESC sd = {}; sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP; sd.MaxLOD = D3D11_FLOAT32_MAX;
	ComPtr<ID3D11SamplerState> point; dev->CreateSamplerState(&sd, point.GetAddressOf());
	RT colorRT = makeRT(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);  // shade 出力 (= TAA 入力)
	RT taaRT   = makeRT(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);  // TAA 出力

	std::vector<std::uint32_t> gridIdx; genGridIndices(gridIdx);
	std::filesystem::create_directories("evidence");

	std::printf("gpu_sim_seam (#21b): GeometryPass3D -> shade -> MotionVectorPass.drawMeshDeforming -> TAA\n");
	std::printf("  scene: deforming cloth grid + spinning bar, %d frames, %dx%d\n", kFrames, kW, kH);

	for (Mode mode : {Mode::Latest, Mode::InterpTickMv, Mode::InterpPresentedMv})
	{
		// パスはモードごとに作り直す (TAA 履歴を空から)。
		mr::GeometryPass3D geom; geom.init(dev.Get(), kW, kH);
		mr::MotionVectorPass mv; mv.init(dev.Get(), kW, kH);
		mr::TAAEffect taa; taa.init(dev.Get(), kW, kH);

		std::vector<std::uint8_t> lastTaa, lastColor;
		double shimmerSum = 0.0; int shimmerN = 0;
		constexpr int kShimmerWarmup = 12;
		{
			char dir[128];
			std::snprintf(dir, sizeof(dir), "evidence/gpu_seam_frames/%s", modeName(mode));
			std::filesystem::create_directories(dir);
		}
		for (int f = 0; f < kFrames; ++f)
		{
			const float t = f * kDt;
			// 提示メッシュ (今表示する形) = 時刻 t。
			std::vector<Vertex3D> gridCur, barCur; std::vector<std::uint32_t> barIdx;
			genGrid(t, gridCur);
			genBar(t * 3.2f, barCur, barIdx);

			// prev メッシュ (velocity 基準) をモードで切替。
			//   A: prev=cur            → velocity 0
			//   B: prev=t-tick         → sim tick 分の過大 MV
			//   C: prev=t-1提示フレーム → 実移動と一致
			float tPrev = t;
			if (mode == Mode::InterpTickMv)      { tPrev = t - kTickSpan * kDt; }
			else if (mode == Mode::InterpPresentedMv) { tPrev = t - kDt; }
			std::vector<Vertex3D> gridPrev, barPrev; std::vector<std::uint32_t> barIdx2;
			genGrid(tPrev, gridPrev);
			genBar(tPrev * 3.2f, barPrev, barIdx2);

			ComPtr<ID3D11Buffer> gCur = makeVB(dev.Get(), gridCur), gPrev = makeVB(dev.Get(), gridPrev);
			ComPtr<ID3D11Buffer> gIb = makeIB(dev.Get(), gridIdx);
			ComPtr<ID3D11Buffer> bCur = makeVB(dev.Get(), barCur), bPrev = makeVB(dev.Get(), barPrev);
			ComPtr<ID3D11Buffer> bIb = makeIB(dev.Get(), barIdx);
			const sgc::Mat4f I = sgc::Mat4f::identity();

			// 1) geometry: depth/normal/objectId (現メッシュ)。
			geom.setCamera(cam.viewMatrix(), cam.projectionMatrix());
			geom.begin(ctx.Get());
			geom.drawMesh(ctx.Get(), gCur.Get(), gIb.Get(), static_cast<std::uint32_t>(gridIdx.size()), I, 1u);
			geom.drawMesh(ctx.Get(), bCur.Get(), bIb.Get(), static_cast<std::uint32_t>(barIdx.size()), I, 2u);
			geom.end(ctx.Get());

			// 2) shade: normal+objectId → color (RGBA16F)。
			{
				ID3D11RenderTargetView* rtv = colorRT.rtv.Get();
				ctx->OMSetRenderTargets(1, &rtv, nullptr);
				D3D11_VIEWPORT vp = {}; vp.Width = kW; vp.Height = kH; vp.MaxDepth = 1.0f;
				ctx->RSSetViewports(1, &vp);
				ID3D11ShaderResourceView* srvs[3] = {geom.normalSRV(), geom.objectIdSRV(), geom.depthSRV()};
				ctx->PSSetShaderResources(0, 3, srvs);
				ID3D11SamplerState* s = point.Get(); ctx->PSSetSamplers(0, 1, &s);
				ctx->IASetInputLayout(nullptr);
				ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				ctx->VSSetShader(shadeVs.Get(), nullptr, 0);
				ctx->PSSetShader(shadePs.Get(), nullptr, 0);
				ctx->Draw(3, 0);
				ID3D11ShaderResourceView* nul[3] = {nullptr, nullptr, nullptr};
				ctx->PSSetShaderResources(0, 3, nul);
				ID3D11RenderTargetView* nrt = nullptr; ctx->OMSetRenderTargets(1, &nrt, nullptr);
			}

			// 3) velocity: 提示メッシュ (cur) と prev メッシュから (#21a drawMeshDeforming)。
			mv.setCamera(cam.viewMatrix(), cam.projectionMatrix(), cam.viewMatrix(), cam.projectionMatrix());
			mv.begin(ctx.Get());
			mv.drawMeshDeforming(ctx.Get(), gCur.Get(), gPrev.Get(), gIb.Get(),
			                     static_cast<std::uint32_t>(gridIdx.size()), I, I);
			mv.drawMeshDeforming(ctx.Get(), bCur.Get(), bPrev.Get(), bIb.Get(),
			                     static_cast<std::uint32_t>(barIdx.size()), I, I);
			mv.end(ctx.Get());

			// 4) TAA: color + velocity → 蓄積。mode A は velocity を渡さない (0 = 動き補償なし)。
			if (mode != Mode::Latest) { taa.setVelocitySRV(mv.velocitySRV()); }
			else { taa.setVelocitySRV(nullptr); }
			taa.apply(ctx.Get(), colorRT.srv.Get(), taaRT.rtv.Get(), kW, kH);
			taa.advanceFrame();

			// 毎フレーム readback: 連番出力（動画比較用）+ シマー計測。
			const std::vector<std::uint8_t> taaNow = readbackRGBA8(dev.Get(), ctx.Get(), taaRT.tex.Get());
			const std::vector<std::uint8_t> colorNow = readbackRGBA8(dev.Get(), ctx.Get(), colorRT.tex.Get());
			char fp[160];
			std::snprintf(fp, sizeof(fp), "evidence/gpu_seam_frames/%s/frame_%04d.png",
			              modeName(mode), f);
			(void)mr::savePixelsToPng(taaNow.data(), kW, kH, fp);
			if (f >= kShimmerWarmup && !lastTaa.empty())
			{
				shimmerSum += artifactShimmer(taaNow, colorNow, lastTaa, lastColor);
				++shimmerN;
			}
			lastTaa = taaNow;
			lastColor = colorNow;
		}

		const std::string path = std::string("evidence/gpu_sim_seam_") + modeName(mode) + ".png";
		(void)mr::savePixelsToPng(lastTaa.data(), kW, kH, path);
		const double ghost = objectGhost(lastTaa, lastColor);
		const double shimmer = shimmerN ? shimmerSum / shimmerN : 0.0;
		std::printf("  mode %s: shimmer(temporal) = %.3f  residual-ghost = %.3f  -> %s\n",
		            modeName(mode), shimmer, ghost, path.c_str());
	}

	std::printf("gpu_sim_seam: done. 期待: C < B、A は MV 無しでボケ。\n");
	return 0;
}

// ════════════════ インタラクティブモード（既定）════════════════
// ウィンドウ + スワップチェーンでリアルタイム実行する。
//   1/2/3: 提示モード切替 (A/B/C)   T: TAA on/off   Esc: 終了
// 30Hz 固定ステップを実時間で回し、提示は表示レート（vsync）で行う。

namespace
{
// 出力 blit 用: TAA 結果（RGBA16F）をバックバッファへコピーする PS。
constexpr std::string_view COPY_PS = R"hlsl(
Texture2D<float4> Src : register(t0);
SamplerState PointClamp : register(s0);
float4 PSMain(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET
{
    return float4(Src.SampleLevel(PointClamp, uv, 0).rgb, 1);
}
)hlsl";

// モーションブラー: velocity を「安全網なしで生で」使う消費者。
// MV が嘘をつくと、ブラーの尾の長さ・方向がそのまま狂う＝問題が結果として見える。
// フレーム生成（DLSS3/FSR3 の簡易版）: MV を信じて「次の見え」を捏造する。
// 実フレームと交互に表示。MV が嘘なら捏造フレームがその嘘の分だけズレる:
//   A(MV=0): 捏造=静止画 → 左だけ低 Hz のガタつき / B(過大): 先に飛びすぎて戻る → 振動。
constexpr std::string_view FGEN_PS = R"hlsl(
Texture2D<float4> Src : register(t0);
Texture2D<float2> Vel : register(t1);
SamplerState PointClamp : register(s0);
float4 PSMain(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET
{
    float2 v = Vel.SampleLevel(PointClamp, uv, 0);   // UV 単位 / 提示フレーム間の移動量
    return float4(Src.SampleLevel(PointClamp, uv - v, 0).rgb, 1);
}
)hlsl";

// MV 可視化: 嘘そのものを見せる。方向→色 (R=右+, G=下+)、明るさ→大きさ。
// 動いているのに暗い = MV が出ていない(A)。実際の動きより明るすぎる = MV 過大(B)。
constexpr std::string_view MVVIS_PS = R"hlsl(
Texture2D<float2> Vel : register(t1);
SamplerState PointClamp : register(s0);
float4 PSMain(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET
{
    float2 v = Vel.SampleLevel(PointClamp, uv, 0) * 512.0;  // px 換算
    float mag = length(v);
    float3 dir = float3(0.5 + v.x * 0.05, 0.5 + v.y * 0.05, 0.25);
    float bright = saturate(mag / 12.0);                     // 12px/フレームで飽和
    return float4(dir * bright + float3(0.02, 0.02, 0.03), 1);
}
)hlsl";

bool keyPressedOnce(int vk, bool& held)
{
	const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
	const bool fired = down && !held;
	held = down;
	return fired;
}

// ── 実モデル: Alicia (VRM, ©dwango) — マテリアル範囲 + ベースカラーテクスチャ込み ──
struct PrimRange { UINT first = 0; UINT count = 0; int tex = -1; };

bool loadAliciaBase(std::vector<Vertex3D>& outVerts, std::vector<std::uint32_t>& outIdx,
                    std::vector<PrimRange>& outPrims,
                    std::vector<mitiru::render::CpuTexture>& outTex,
                    vmd::Rig* outRig = nullptr, std::vector<Vertex3D>* outRawBase = nullptr)
{
	namespace mr = mitiru::render;
	auto scene = mr::loadGltfSceneFromFile(
		MITIRU_SOURCE_DIR "/assets/research/alicia/Alicia_VRM/Alicia/VRM/AliciaSolid.vrm");
	if (!scene) { return false; }
	std::vector<int> matToTex(scene->materials.size(), -1);
	std::vector<Vertex3D> verts;
	std::vector<std::uint32_t> idx;
	int meshIdx = 0;
	for (const auto& gm : scene->meshes)
	{
		for (const auto& prim : gm.primitives)
		{
			PrimRange r;
			r.first = static_cast<UINT>(idx.size());
			const auto base = static_cast<std::uint32_t>(verts.size());
			verts.insert(verts.end(), prim.vertices.begin(), prim.vertices.end());
			for (const auto i : prim.indices) { idx.push_back(base + i); }
			r.count = static_cast<UINT>(idx.size()) - r.first;
			const int mi = prim.materialIndex;
			if (mi >= 0 && mi < static_cast<int>(scene->materials.size())
			    && scene->materials[static_cast<std::size_t>(mi)].baseColorTexture.valid())
			{
				if (matToTex[static_cast<std::size_t>(mi)] < 0)
				{
					matToTex[static_cast<std::size_t>(mi)] = static_cast<int>(outTex.size());
					outTex.push_back(scene->materials[static_cast<std::size_t>(mi)].baseColorTexture);
				}
				r.tex = matToTex[static_cast<std::size_t>(mi)];
			}
			outPrims.push_back(r);
			if (outRig)
			{
				// Alicia は node 検査で mesh i → skin i の恒等対応をデータ確認済み
				// （エンジンに node の mesh/skin index が無いため。汎用化は #24 起票）。
				vmd::MeshChunk c;
				c.vertFirst = base;
				c.vertCount = prim.vertices.size();
				c.skinIndex = meshIdx;
				c.binding = prim.skin;
				outRig->chunks.push_back(std::move(c));
			}
		}
		++meshIdx;
	}
	if (verts.empty()) { return false; }
	if (outRig && outRawBase)
	{
		*outRawBase = verts; // バインドポーズ（未正規化）— スキニング元
		outRig->nodes = scene->nodes;
		outRig->skins = scene->skins;
		outRig->buildIndex();
		// 正規化パラメータ: MeshNormalizer::normalize(2.4) + Y センタリングと同じ結果になるよう
		// 「bbox 中心を原点へ、最大寸法 → 2.4」をスキン後に適用する。
		sgc::Vec3f mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
		for (const auto& v : verts)
		{
			mn = {std::min(mn.x, v.position.x), std::min(mn.y, v.position.y), std::min(mn.z, v.position.z)};
			mx = {std::max(mx.x, v.position.x), std::max(mx.y, v.position.y), std::max(mx.z, v.position.z)};
		}
		const float maxDim = std::max({mx.x - mn.x, mx.y - mn.y, mx.z - mn.z});
		outRig->normCenter = {(mn.x + mx.x) * 0.5f, (mn.y + mx.y) * 0.5f, (mn.z + mx.z) * 0.5f};
		outRig->normScale = maxDim > 1e-8f ? 2.4f / maxDim : 1.0f;
	}
	mr::Mesh m;
	m.setVertices(std::move(verts));
	m.setIndices(std::move(idx));
	mr::MeshNormalizer::normalize(m, 2.4f); // 注: 既定で足元 Y=0 に置く
	outVerts = m.vertices();
	outIdx = m.indices();
	// 完全センタリング: Y も中心を原点へ（カメラが原点を向くため）
	float minY = 1e9f, maxY = -1e9f;
	for (const auto& v : outVerts) { minY = std::min(minY, v.position.y); maxY = std::max(maxY, v.position.y); }
	const float cy = (minY + maxY) * 0.5f;
	for (auto& v : outVerts) { v.position.y -= cy; }
	return true;
}

// ── テクスチャ付きフォワードカラーパス（#17 CpuTexture → GPU）──
// 行列規約は GeometryPass3D と同一: toHLSL(toGlm()) + mul(vector, matrix)。
constexpr std::string_view TEX_VS = R"hlsl(
cbuffer CB : register(b0) { float4x4 World; float4x4 View; float4x4 Proj; };
struct VSIn  { float3 pos : POSITION; float3 n : NORMAL; float2 uv : TEXCOORD0; };
struct VSOut { float4 pos : SV_POSITION; float3 n : NORMAL; float2 uv : TEXCOORD0; };
VSOut VSMain(VSIn i)
{
    VSOut o;
    float4 wc = mul(float4(i.pos, 1.0), World);
    o.pos = mul(mul(wc, View), Proj);
    o.n = normalize(mul(float4(i.n, 0.0), World).xyz);
    o.uv = i.uv;
    return o;
}
)hlsl";
constexpr std::string_view TEX_PS = R"hlsl(
Texture2D Albedo : register(t0);
SamplerState Lin : register(s0);
struct PSIn { float4 pos : SV_POSITION; float3 n : NORMAL; float2 uv : TEXCOORD0; };
float4 PSMain(PSIn i) : SV_TARGET
{
    float3 L = normalize(float3(0.35, 0.5, 0.8));
    float ndl = saturate(dot(normalize(i.n), L)) * 0.65 + 0.35;
    float4 a = Albedo.Sample(Lin, i.uv);
    clip(a.a - 0.5);   // カットアウト（まつ毛・前髪等）— 透明部を捨てて「顔の中身が透ける」のを防ぐ
    return float4(a.rgb * ndl, 1);
}
)hlsl";
struct TexCB { float world[4][4]; float view[4][4]; float proj[4][4]; };

ComPtr<ID3D11VertexShader> compileVSBlob(ID3D11Device* d, std::string_view s, ComPtr<ID3DBlob>& outBlob)
{
	ComPtr<ID3DBlob> e;
	if (FAILED(D3DCompile(s.data(), s.size(), nullptr, nullptr, nullptr, "VSMain", "vs_5_0", 0, 0,
	                      outBlob.GetAddressOf(), e.GetAddressOf())))
	{
		std::printf("tex VS compile failed: %s\n", e ? static_cast<const char*>(e->GetBufferPointer()) : "?");
		return {};
	}
	ComPtr<ID3D11VertexShader> vs;
	d->CreateVertexShader(outBlob->GetBufferPointer(), outBlob->GetBufferSize(), nullptr, vs.GetAddressOf());
	return vs;
}

ComPtr<ID3D11ShaderResourceView> makeTexSRV(ID3D11Device* dev, const mitiru::render::CpuTexture& t)
{
	D3D11_TEXTURE2D_DESC d = {};
	d.Width = static_cast<UINT>(t.width); d.Height = static_cast<UINT>(t.height);
	d.MipLevels = 1; d.ArraySize = 1; d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	d.SampleDesc.Count = 1; d.Usage = D3D11_USAGE_IMMUTABLE; d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	D3D11_SUBRESOURCE_DATA s = {}; s.pSysMem = t.rgba.data();
	s.SysMemPitch = static_cast<UINT>(t.width) * 4;
	ComPtr<ID3D11Texture2D> tex;
	if (FAILED(dev->CreateTexture2D(&d, &s, tex.GetAddressOf()))) { return {}; }
	ComPtr<ID3D11ShaderResourceView> srv;
	dev->CreateShaderResourceView(tex.Get(), nullptr, srv.GetAddressOf());
	return srv;
}

// ── モーション: ターンテーブル回転 + 上体の揺れ（per-vertex 変形）──
void genModel(double t, const std::vector<Vertex3D>& base, std::vector<Vertex3D>& out)
{
	out = base;
	const float yaw = static_cast<float>(t) * 1.6f;                 // 回転
	const float cy = std::cos(yaw), sy = std::sin(yaw);
	const float swayPhase = static_cast<float>(t) * 3.0f;
	for (auto& v : out)
	{
		// 上体ほど大きく横に揺らす（y は正規化済みで概ね [-1.2, 1.2]）
		const float w = std::max(0.0f, v.position.y + 1.2f) * 0.5f; // 0(足)〜1.2(頭)
		const float sway = 0.10f * w * std::sin(swayPhase + v.position.y * 1.2f);
		const float px = v.position.x + sway;
		v.position = {cy * px + sy * v.position.z, v.position.y, -sy * px + cy * v.position.z};
		const sgc::Vec3f n = v.normal;
		v.normal = {cy * n.x + sy * n.z, n.y, -sy * n.x + cy * n.z};
	}
}
} // namespace

int runInteractive()
{
	ComPtr<ID3D11Device> dev; ComPtr<ID3D11DeviceContext> ctx;
	D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
	D3D_FEATURE_LEVEL got;
	if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2,
	                             D3D11_SDK_VERSION, dev.GetAddressOf(), &got, ctx.GetAddressOf())))
	{
		std::printf("gpu_sim_seam: no DX11 hardware\n");
		return 1;
	}

	namespace mr = mitiru::render;
	mitiru::Win32Window win(
		"gpu_sim_seam  [1/2/3: mode  T: TAA  Esc: quit]", kW, kH,
		mitiru::DisplayMode::Windowed, false);
	mitiru::gfx::Dx11SwapChain swap(dev.Get(), win.getHandle(), kW, kH);

	mr::Camera3D cam;
	cam.setPosition({0.0f, 0.0f, 3.4f});
	cam.setTarget({0.0f, 0.0f, 0.0f});
	cam.setFov(1.0f);
	cam.setAspectRatio(1.0f);

	ComPtr<ID3D11VertexShader> shadeVs = compileVS(dev.Get(), SHADE_VS);
	ComPtr<ID3D11PixelShader>  shadePs = compilePS(dev.Get(), SHADE_PS);
	ComPtr<ID3D11PixelShader>  copyPs  = compilePS(dev.Get(), COPY_PS);
	ComPtr<ID3D11PixelShader>  fgenPs = compilePS(dev.Get(), FGEN_PS);
	ComPtr<ID3D11PixelShader>  mvvisPs = compilePS(dev.Get(), MVVIS_PS);
	D3D11_SAMPLER_DESC sd = {}; sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP; sd.MaxLOD = D3D11_FLOAT32_MAX;
	ComPtr<ID3D11SamplerState> point; dev->CreateSamplerState(&sd, point.GetAddressOf());
	RT colorRT = makeRT(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
	RT taaRT   = makeRT(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);


	// 画面分割比較: 左パネル(可変モード) / 右パネル(提案=C 固定) を同一フレームで並べる。
	mr::MotionVectorPass mvL; mvL.init(dev.Get(), kW, kH);
	mr::MotionVectorPass mvR; mvR.init(dev.Get(), kW, kH);
	auto taaL = std::make_unique<mr::TAAEffect>(); taaL->init(dev.Get(), kW, kH);
	auto taaR = std::make_unique<mr::TAAEffect>(); taaR->init(dev.Get(), kW, kH);
	RT taaRTL = makeRT(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
	// シザー有効のラスタライザ（分割合成用）。
	ComPtr<ID3D11RasterizerState> scissorRS;
	{
		D3D11_RASTERIZER_DESC rd = {};
		rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_NONE; rd.ScissorEnable = TRUE;
		dev->CreateRasterizerState(&rd, scissorRS.GetAddressOf());
	}

	// 実モデル: Alicia (VRM)。失敗時はエラー終了（デモの主役なので fallback しない）。
	std::vector<Vertex3D> modelBase;
	std::vector<std::uint32_t> modelIdx;
	std::vector<PrimRange> modelPrims;
	std::vector<mr::CpuTexture> modelTexData;
	vmd::Rig rig;
	std::vector<Vertex3D> rawBase; // バインドポーズ（未正規化）— VMD スキニング元
	if (!loadAliciaBase(modelBase, modelIdx, modelPrims, modelTexData, &rig, &rawBase))
	{
		MessageBoxA(nullptr, "AliciaSolid.vrm が読めませんでした\n(assets/research/alicia/...)",
			"gpu_sim_seam", MB_ICONERROR);
		return 1;
	}

	// VMD モーション（assets/research/alicia/full/.../MMD Motion/ の最初の .vmd）。
	// 読めなければ従来の手続きモーション（ターンテーブル + 揺れ）にフォールバック。
	vmd::VmdMotion motion;
	bool hasMotion = false;
	{
		namespace fs = std::filesystem;
		const fs::path dir = fs::path(MITIRU_SOURCE_DIR) / "assets/research/alicia/full/Alicia/MMD Motion";
		std::error_code ec;
		for (const auto& e : fs::directory_iterator(dir, ec))
		{
			if (e.path().extension() == L".vmd" && vmd::loadVmd(e.path(), motion))
			{
				hasMotion = true;
				break;
			}
		}
		if (!hasMotion) { std::printf("vmd: no motion found, fallback to procedural\n"); }
	}

	// テクスチャ付きフォワードパスの GPU 資源。
	ComPtr<ID3DBlob> texVsBlob;
	ComPtr<ID3D11VertexShader> texVs = compileVSBlob(dev.Get(), TEX_VS, texVsBlob);
	ComPtr<ID3D11PixelShader>  texPs = compilePS(dev.Get(), TEX_PS);
	ComPtr<ID3D11InputLayout> texLayout;
	{
		const D3D11_INPUT_ELEMENT_DESC el[] = {
			{"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
			{"NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
			{"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0},
		};
		dev->CreateInputLayout(el, 3, texVsBlob->GetBufferPointer(), texVsBlob->GetBufferSize(),
			texLayout.GetAddressOf());
	}
	ComPtr<ID3D11Buffer> texCb;
	{
		D3D11_BUFFER_DESC d = {};
		d.ByteWidth = sizeof(TexCB); d.Usage = D3D11_USAGE_DYNAMIC;
		d.BindFlags = D3D11_BIND_CONSTANT_BUFFER; d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		dev->CreateBuffer(&d, nullptr, texCb.GetAddressOf());
	}
	D3D11_SAMPLER_DESC lsd = {}; lsd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	lsd.AddressU = lsd.AddressV = lsd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP; lsd.MaxLOD = D3D11_FLOAT32_MAX;
	ComPtr<ID3D11SamplerState> linear; dev->CreateSamplerState(&lsd, linear.GetAddressOf());
	std::vector<ComPtr<ID3D11ShaderResourceView>> texSrvs;
	for (const auto& t : modelTexData) { texSrvs.push_back(makeTexSRV(dev.Get(), t)); }
	mr::CpuTexture whiteTex; whiteTex.width = 1; whiteTex.height = 1; whiteTex.rgba = {200, 200, 205, 255};
	ComPtr<ID3D11ShaderResourceView> whiteSrv = makeTexSRV(dev.Get(), whiteTex);
	// 深度バッファ（フォワードパス用）。
	ComPtr<ID3D11Texture2D> depthTex; ComPtr<ID3D11DepthStencilView> dsv;
	{
		D3D11_TEXTURE2D_DESC d = {};
		d.Width = kW; d.Height = kH; d.MipLevels = 1; d.ArraySize = 1;
		d.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; d.SampleDesc.Count = 1;
		d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = D3D11_BIND_DEPTH_STENCIL;
		dev->CreateTexture2D(&d, nullptr, depthTex.GetAddressOf());
		dev->CreateDepthStencilView(depthTex.Get(), nullptr, dsv.GetAddressOf());
	}

	// カメラ操作（矢印: 周回 / PgUp・PgDn: ズーム）。
	float camYaw = 0.0f, camPitch = 0.12f, camDist = 3.6f;

	Mode modeL = Mode::InterpTickMv; // 左パネル: 既定は「業界の実情」。右は常に提案(C)。
	int view = 1;                    // 0: TAA / 1: FrameGen(結果) / 2: MV可視化(原因)
	int tickSpan = kTickSpan;        // S: sim の粗さ（提示フレーム数/1 tick）4→8→16
	float simDt = kFixedDtSim;
	bool h1 = false, h2 = false, h3 = false, hM = false, hS = false;
	float acc = 0.0f;
	long long simTick = 0;
	double lastPresentedTau = 0.0;
	auto prevClock = std::chrono::steady_clock::now();
	POINT lastCursor = {}; GetCursorPos(&lastCursor);

	auto updateTitle = [&]() {
		const char* viewName = (view == 0) ? "TAA" : (view == 1) ? "FRAME GEN" : "MV VISUALIZE";
		char buf[240];
		std::snprintf(buf, sizeof(buf),
			"gpu_sim_seam  LEFT=%s | RIGHT=C(ours)  VIEW=%s  SIM=%.2gHz  [1/2/3: left  M: view  S: sim Hz  drag: cam  Esc]",
			modeName(modeL), viewName, 60.0 / tickSpan);
		SetWindowTextA(win.getHandle(), buf);
	};
	updateTitle();

	std::vector<Vertex3D> prevCurCache; // 前フレームの提示ジオメトリ（VMD 経路の再計算回避）
	int frameCount = 0;
	int totalFrames = 0;
	float fpsAcc = 0.0f;
	bool hP = false, hB = false, hF = false;
	int shotIdx = 0;
	bool showBind = false;   // B: バインドポーズ表示（リターゲット診断用）
	bool faceCam = false;    // F: 顔アップカメラ
	const vmd::VmdMotion emptyMotion; // バインドポーズ用（トラック無し）

	// VRM はカリング両面前提の素材が多い（顔・髪・スカート）→ フォワードは両面描画。
	ComPtr<ID3D11RasterizerState> noCullRS;
	{
		D3D11_RASTERIZER_DESC rd = {};
		rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_NONE; rd.DepthClipEnable = TRUE;
		dev->CreateRasterizerState(&rd, noCullRS.GetAddressOf());
	}

	while (!win.shouldClose())
	{
		win.pollEvents();
		const bool focused = (GetForegroundWindow() == win.getHandle());
		if (focused && (GetAsyncKeyState(VK_ESCAPE) & 0x8000)) { break; }
		bool changed = false;
		if (keyPressedOnce('1', h1)) { modeL = Mode::Latest; changed = true; }
		if (keyPressedOnce('2', h2)) { modeL = Mode::InterpTickMv; changed = true; }
		if (keyPressedOnce('3', h3)) { modeL = Mode::InterpPresentedMv; changed = true; }
		if (keyPressedOnce('M', hM)) { view = (view + 1) % 3; changed = true; }
		if (keyPressedOnce('B', hB)) { showBind = !showBind; }
		if (keyPressedOnce('F', hF)) { faceCam = !faceCam; }
		if (keyPressedOnce('S', hS))
		{
			tickSpan = (tickSpan == 4) ? 8 : (tickSpan == 8) ? 16 : 4;
			simDt = static_cast<float>(tickSpan) * kDt;
			simTick = 0; acc = 0.0f; lastPresentedTau = 0.0; prevCurCache.clear();
			updateTitle();
		}
		if (changed)
		{
			taaL = std::make_unique<mr::TAAEffect>(); taaL->init(dev.Get(), kW, kH);
			taaR = std::make_unique<mr::TAAEffect>(); taaR->init(dev.Get(), kW, kH);
			updateTitle();
		}

		const auto now = std::chrono::steady_clock::now();
		float dt = std::chrono::duration<float>(now - prevClock).count();
		prevClock = now;
		dt = std::min(dt, 0.1f);

		// カメラ操作: 左ドラッグ=周回 / 右ドラッグ上下=ズーム（矢印・PgUp/PgDn も併用可）。
		POINT cursor; GetCursorPos(&cursor);
		const float mdx = static_cast<float>(cursor.x - lastCursor.x);
		const float mdy = static_cast<float>(cursor.y - lastCursor.y);
		lastCursor = cursor;
		if (focused && (GetAsyncKeyState(VK_LBUTTON) & 0x8000))
		{
			camYaw += mdx * 0.008f;
			camPitch = std::clamp(camPitch + mdy * 0.006f, -1.2f, 1.2f);
		}
		if (focused && (GetAsyncKeyState(VK_RBUTTON) & 0x8000))
		{
			camDist = std::clamp(camDist + mdy * 0.012f, 1.4f, 8.0f);
		}
		if (GetAsyncKeyState(VK_LEFT) & 0x8000)  { camYaw -= 1.8f * dt; }
		if (GetAsyncKeyState(VK_RIGHT) & 0x8000) { camYaw += 1.8f * dt; }
		if (GetAsyncKeyState(VK_UP) & 0x8000)    { camPitch = std::min(1.2f, camPitch + 1.2f * dt); }
		if (GetAsyncKeyState(VK_DOWN) & 0x8000)  { camPitch = std::max(-1.2f, camPitch - 1.2f * dt); }
		if (GetAsyncKeyState(VK_PRIOR) & 0x8000) { camDist = std::max(1.4f, camDist - 2.4f * dt); }
		if (GetAsyncKeyState(VK_NEXT) & 0x8000)  { camDist = std::min(8.0f, camDist + 2.4f * dt); }
		const float cpy = std::cos(camPitch);
		const float dist = faceCam ? 1.5f : camDist;
		const float ty = faceCam ? 0.62f : 0.0f;
		cam.setPosition({dist * std::sin(camYaw) * cpy,
		                 ty + dist * std::sin(camPitch),
		                 -dist * std::cos(camYaw) * cpy});
		cam.setTarget({0.0f, ty, 0.0f});

		acc += dt;
		while (acc >= simDt) { acc -= simDt; ++simTick; }
		const double tau = (double)simTick * simDt + acc; // 提示時刻（連続）

		++frameCount;
		++totalFrames;
		fpsAcc += dt;
		if (fpsAcc >= 2.0f)
		{
			std::printf("fps: %.1f\n", frameCount / fpsAcc);
			std::fflush(stdout);
			frameCount = 0; fpsAcc = 0.0f;
		}

		// FRAME GEN ビュー: 1 フレームおきに実描画をスキップし、前の実フレームの
		// color + 各パネルの velocity から「捏造フレーム」を合成して見せる
		// （DLSS3/FSR3 と同じ原理の簡易版。MV が嘘なら捏造フレームがその分ズレる）。
		const bool fakeFrame = (view == 1) && (totalFrames & 1);
		if (!fakeFrame)
		{
		// 提示ジオメトリは両パネル共通（補間）。差は velocity（MV）だけ:
		//   A: MV=0（Unity の布ゴーストバグそのもの） B: 1 tick 分の過大 MV  C: 提示 MV（提案）
		std::vector<Vertex3D> modelCur, modelPrevDisp, modelPrevTick;
		if (hasMotion)
		{
			const vmd::VmdMotion& mo = showBind ? emptyMotion : motion;
			vmd::poseModel(rig, mo, tau, rawBase, modelCur);
			// 「前回提示した状態」は前フレームの modelCur そのもの → 再計算せずキャッシュ再利用
			if (prevCurCache.empty()) { vmd::poseModel(rig, mo, lastPresentedTau, rawBase, prevCurCache); }
			modelPrevDisp = std::move(prevCurCache);
			vmd::poseModel(rig, mo, tau - simDt, rawBase, modelPrevTick);
			prevCurCache = modelCur;
		}
		else
		{
			genModel(tau, modelBase, modelCur);
			genModel(lastPresentedTau, modelBase, modelPrevDisp);
			genModel(tau - simDt, modelBase, modelPrevTick);
		}
		lastPresentedTau = tau;

		ComPtr<ID3D11Buffer> mCur = makeVB(dev.Get(), modelCur);
		ComPtr<ID3D11Buffer> mPrevDisp = makeVB(dev.Get(), modelPrevDisp);
		ComPtr<ID3D11Buffer> mPrevTick = makeVB(dev.Get(), modelPrevTick);
		ComPtr<ID3D11Buffer> mIb = makeIB(dev.Get(), modelIdx);
		const sgc::Mat4f I = sgc::Mat4f::identity();
		ID3D11Buffer* prevL = (modeL == Mode::Latest) ? mCur.Get()
		                    : (modeL == Mode::InterpTickMv) ? mPrevTick.Get() : mPrevDisp.Get();

		// 1) color: テクスチャ付きフォワード描画（マテリアル範囲ごとに SRV を差し替え）。
		{
			const float bg[4] = {0.04f, 0.05f, 0.08f, 1.0f};
			ctx->ClearRenderTargetView(colorRT.rtv.Get(), bg);
			ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
			ID3D11RenderTargetView* rtv = colorRT.rtv.Get();
			ctx->OMSetRenderTargets(1, &rtv, dsv.Get());
			D3D11_VIEWPORT vp = {}; vp.Width = kW; vp.Height = kH; vp.MaxDepth = 1.0f;
			ctx->RSSetViewports(1, &vp);
			ctx->RSSetState(noCullRS.Get()); // VRM は両面素材が多い（顔・髪・スカート）
			// 行列規約: GeometryPass3D と同じ toHLSL(toGlm()) + mul(vector, matrix)。
			D3D11_MAPPED_SUBRESOURCE map = {};
			if (SUCCEEDED(ctx->Map(texCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &map)))
			{
				auto* cb = static_cast<TexCB*>(map.pData);
				mr::toHLSL(cb->world, mr::toGlm(I));
				mr::toHLSL(cb->view, mr::toGlm(cam.viewMatrix()));
				mr::toHLSL(cb->proj, mr::toGlm(cam.projectionMatrix()));
				ctx->Unmap(texCb.Get(), 0);
			}
			ID3D11Buffer* cbp = texCb.Get();
			ctx->VSSetConstantBuffers(0, 1, &cbp);
			const UINT stride = sizeof(Vertex3D), offset = 0;
			ID3D11Buffer* vb = mCur.Get();
			ctx->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
			ctx->IASetIndexBuffer(mIb.Get(), DXGI_FORMAT_R32_UINT, 0);
			ctx->IASetInputLayout(texLayout.Get());
			ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			ctx->VSSetShader(texVs.Get(), nullptr, 0);
			ctx->PSSetShader(texPs.Get(), nullptr, 0);
			ID3D11SamplerState* s = linear.Get();
			ctx->PSSetSamplers(0, 1, &s);
			for (const auto& r : modelPrims)
			{
				ID3D11ShaderResourceView* srv =
					(r.tex >= 0) ? texSrvs[static_cast<std::size_t>(r.tex)].Get() : whiteSrv.Get();
				ctx->PSSetShaderResources(0, 1, &srv);
				ctx->DrawIndexed(r.count, r.first, 0);
			}
			ctx->RSSetState(nullptr);
			ID3D11ShaderResourceView* nul = nullptr;
			ctx->PSSetShaderResources(0, 1, &nul);
			ID3D11RenderTargetView* nrt = nullptr;
			ctx->OMSetRenderTargets(1, &nrt, nullptr);
		}

		// 3) velocity（#21a）
		mvL.setCamera(cam.viewMatrix(), cam.projectionMatrix(), cam.viewMatrix(), cam.projectionMatrix());
		mvL.begin(ctx.Get());
		mvL.drawMeshDeforming(ctx.Get(), mCur.Get(), prevL, mIb.Get(), (std::uint32_t)modelIdx.size(), I, I);
		mvL.end(ctx.Get());
		mvR.setCamera(cam.viewMatrix(), cam.projectionMatrix(), cam.viewMatrix(), cam.projectionMatrix());
		mvR.begin(ctx.Get());
		mvR.drawMeshDeforming(ctx.Get(), mCur.Get(), mPrevDisp.Get(), mIb.Get(), (std::uint32_t)modelIdx.size(), I, I);
		mvR.end(ctx.Get());
		} // !fakeFrame（捏造フレームは前の実フレームの color/velocity をそのまま使う）

		// 4) view ごとの出力ソースを左右それぞれ用意。
		ID3D11ShaderResourceView* shownL = colorRT.srv.Get();
		ID3D11ShaderResourceView* shownR = colorRT.srv.Get();
		ID3D11PixelShader* outPs = copyPs.Get();
		if (view == 0)
		{
			taaL->setVelocitySRV(mvL.velocitySRV());
			taaL->apply(ctx.Get(), colorRT.srv.Get(), taaRTL.rtv.Get(), kW, kH);
			taaL->advanceFrame();
			taaR->setVelocitySRV(mvR.velocitySRV());
			taaR->apply(ctx.Get(), colorRT.srv.Get(), taaRT.rtv.Get(), kW, kH);
			taaR->advanceFrame();
			shownL = taaRTL.srv.Get();
			shownR = taaRT.srv.Get();
		}
		else if (view == 1) { outPs = fakeFrame ? fgenPs.Get() : copyPs.Get(); } // 実/捏造を交互に提示
		else if (view == 2) { outPs = mvvisPs.Get(); }   // 原因: MV を直接光らせる

		// 5) 分割合成: 左半分=左パネル(モード可変) / 右半分=提案(C)。
		//    同一フレーム・同一ジオメトリなので、体の中央の継ぎ目で差がそのまま見える。
		{
			ID3D11RenderTargetView* rtv = swap.getRenderTargetView();
			ctx->OMSetRenderTargets(1, &rtv, nullptr);
			D3D11_VIEWPORT vp = {}; vp.Width = kW; vp.Height = kH; vp.MaxDepth = 1.0f;
			ctx->RSSetViewports(1, &vp);
			ctx->RSSetState(scissorRS.Get());
			ctx->IASetInputLayout(nullptr);
			ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			ctx->VSSetShader(shadeVs.Get(), nullptr, 0);
			ctx->PSSetShader(outPs, nullptr, 0);
			ID3D11SamplerState* s = point.Get(); ctx->PSSetSamplers(0, 1, &s);

			const D3D11_RECT leftRect  = {0, 0, kW / 2, kH};
			const D3D11_RECT rightRect = {kW / 2, 0, kW, kH};
			ID3D11ShaderResourceView* srvsL[2] = {shownL, mvL.velocitySRV()};
			ctx->RSSetScissorRects(1, &leftRect);
			ctx->PSSetShaderResources(0, 2, srvsL);
			ctx->Draw(3, 0);
			ID3D11ShaderResourceView* srvsR[2] = {shownR, mvR.velocitySRV()};
			ctx->RSSetScissorRects(1, &rightRect);
			ctx->PSSetShaderResources(0, 2, srvsR);
			ctx->Draw(3, 0);

			ID3D11ShaderResourceView* nul[2] = {nullptr, nullptr};
			ctx->PSSetShaderResources(0, 2, nul);
			ctx->RSSetState(nullptr);
			ID3D11RenderTargetView* nrt = nullptr; ctx->OMSetRenderTargets(1, &nrt, nullptr);
		}
		// スクショ: P キー手動 / 起動後 frame 150・270 で自動（合成後の画面そのもの）。
		if (keyPressedOnce('P', hP) || totalFrames == 150 || totalFrames == 270 || totalFrames == 151)
		{
			ComPtr<ID3D11Resource> bbRes;
			swap.getRenderTargetView()->GetResource(bbRes.GetAddressOf());
			ComPtr<ID3D11Texture2D> bbTex;
			bbRes.As(&bbTex);
			const auto px = readbackBackbuffer(dev.Get(), ctx.Get(), bbTex.Get());
			char sp[128];
			std::snprintf(sp, sizeof(sp), "evidence/vmd_check_%02d.png", shotIdx++);
			(void)mr::savePixelsToPng(px.data(), kW, kH, sp);
			std::printf("shot: %s (frame %d)\n", sp, totalFrames);
			std::fflush(stdout);
		}
		swap.present();
	}
	return 0;
}

int main(int argc, char** argv)
{
	if (argc > 1 && std::string_view(argv[1]) == "--batch") { return runBatch(); }
	return runInteractive();
}
