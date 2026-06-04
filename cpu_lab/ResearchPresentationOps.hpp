#pragma once

/// @file ResearchPresentationOps.hpp
/// @brief 研究プロトタイプ: 固定ステップ sim の提示層（補間・提示 MV・CPU 参照 TAA・指標）
/// @details docs/sim-render-seam-research.md の M1 用。
///          - lerpMesh: sim 状態間の頂点補間（位置 lerp + 法線 lerp 再正規化）
///          - CpuTaa: 決定的な最小 TAA（velocity で history を reproject して EMA。
///            クランプ無し＝MV が誤っているとゴーストが「そのまま」見える計測器）
///          - 指標: MVE（velocity バッファ差）/ GHO（TAA 出力 vs クリーン提示）/
///            JUD（物体画素の平均速度の frame 間分散）
///          検証で固まったらエンジン昇格を検討する。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <mitiru/render/ContourDetect.hpp> // clampCoord
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/render/Mesh.hpp>

namespace research
{

/// @brief 同トポロジ 2 状態の頂点補間メッシュを作る（位置 lerp、法線 lerp+再正規化）。
[[nodiscard]] inline mitiru::render::Mesh lerpMesh(
	const mitiru::render::Mesh& a, const mitiru::render::Mesh& b, float alpha)
{
	using mitiru::render::Vertex3D;
	const auto& va = a.vertices();
	const auto& vb = b.vertices();
	std::vector<Vertex3D> out(va.size());
	const float t = std::clamp(alpha, 0.0f, 1.0f);
	for (std::size_t i = 0; i < va.size() && i < vb.size(); ++i)
	{
		out[i] = va[i];
		out[i].position = va[i].position * (1.0f - t) + vb[i].position * t;
		sgc::Vec3f n = va[i].normal * (1.0f - t) + vb[i].normal * t;
		const float len = std::sqrt(n.dot(n));
		out[i].normal = (len > 1e-6f) ? n * (1.0f / len) : va[i].normal;
	}
	mitiru::render::Mesh m;
	m.setVertices(std::move(out));
	m.setIndices(a.indices());
	return m;
}

/// @brief クランプ付き bilinear（RGB 平面、ch=3）。
[[nodiscard]] inline float rpBilinear(const std::vector<float>& f, int w, int h,
                                      float fx, float fy, int c) noexcept
{
	using mitiru::render::clampCoord;
	const int x0 = clampCoord(static_cast<int>(std::floor(fx)), w);
	const int y0 = clampCoord(static_cast<int>(std::floor(fy)), h);
	const int x1 = clampCoord(x0 + 1, w), y1 = clampCoord(y0 + 1, h);
	const float tx = fx - std::floor(fx), ty = fy - std::floor(fy);
	const auto at = [&](int x, int y) {
		return f[(static_cast<std::size_t>(y) * w + x) * 3 + c];
	};
	return (at(x0, y0) * (1 - tx) + at(x1, y0) * tx) * (1 - ty)
	     + (at(x0, y1) * (1 - tx) + at(x1, y1) * tx) * ty;
}

/// @brief GBuffer から単純シェード RGB を作る（3 バンド、背景は紙白）。
[[nodiscard]] inline std::vector<float> shadeFlat(const mitiru::render::GBuffer& g)
{
	const int w = g.width(), h = g.height();
	const sgc::Vec3f L = sgc::Vec3f{-0.5f, 0.6f, -0.62f}.normalized();
	std::vector<float> rgb(static_cast<std::size_t>(w) * h * 3, 0.96f);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const auto& px = g.readPixel(x, y);
			if (px.objectId == 0u) { continue; }
			const float d = std::max(0.0f, px.normal.dot(L));
			const float band = d > 0.7f ? 1.0f : (d > 0.4f ? 0.75f : 0.5f);
			const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
			rgb[i + 0] = px.albedo.r * band;
			rgb[i + 1] = px.albedo.g * band;
			rgb[i + 2] = px.albedo.b * band;
		}
	}
	return rgb;
}

/// @brief 決定的な最小 TAA（計測器）。history を velocity で reproject し EMA。
/// @details 意図的に近傍クランプ無し: MV が提示運動と食い違うと、その分のゴーストが
///          出力にそのまま現れる（=計測対象を隠さない）。
struct CpuTaa
{
	std::vector<float> history; ///< RGB float
	float historyWeight = 0.9f;

	void reset() { history.clear(); }

	[[nodiscard]] std::vector<float> resolve(const std::vector<float>& rgb,
	                                         const mitiru::render::GBuffer& g)
	{
		const int w = g.width(), h = g.height();
		if (history.size() != rgb.size())
		{
			history = rgb;
			return rgb;
		}
		std::vector<float> out(rgb.size());
		for (int y = 0; y < h; ++y)
		{
			for (int x = 0; x < w; ++x)
			{
				const auto& px = g.readPixel(x, y);
				const float sx = static_cast<float>(x) - px.velocity.x;
				const float sy = static_cast<float>(y) - px.velocity.y;
				const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
				for (int c = 0; c < 3; ++c)
				{
					const float hist = rpBilinear(history, w, h, sx, sy, c);
					out[i + c] = rgb[i + c] * (1.0f - historyWeight) + hist * historyWeight;
				}
			}
		}
		history = out;
		return out;
	}
};

// ───────────────────────── 指標 ─────────────────────────

/// @brief MVE: 条件の velocity と真値 velocity の平均絶対差 [px]（真値側の物体画素のみ）。
[[nodiscard]] inline double motionVectorError(const mitiru::render::GBuffer& cond,
                                              const mitiru::render::GBuffer& truth)
{
	const int w = truth.width(), h = truth.height();
	double sum = 0.0;
	std::size_t n = 0;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			if (truth.readPixel(x, y).objectId == 0u) { continue; }
			const auto& a = cond.readPixel(x, y).velocity;
			const auto& b = truth.readPixel(x, y).velocity;
			sum += std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
			++n;
		}
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

/// @brief 平均絶対差（RGB 平面同士。GHO = TAA 出力 vs クリーン提示）。
[[nodiscard]] inline double meanAbsDiff(const std::vector<float>& a,
                                        const std::vector<float>& b)
{
	double sum = 0.0;
	const std::size_t n = std::min(a.size(), b.size());
	for (std::size_t i = 0; i < n; ++i) { sum += std::abs(a[i] - b[i]); }
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

/// @brief 物体マスクを radius px 膨張した bool マスク（ゴースト尾の出る近傍領域）。
/// @details GHO を全画面平均で取るとエッジのゴーストが希釈されるため、
///          「真値物体の近傍」に計測を限定するためのマスク。分離 2 パス膨張。
[[nodiscard]] inline std::vector<bool> dilatedObjectMask(
	const mitiru::render::GBuffer& g, int radius)
{
	const int w = g.width(), h = g.height();
	std::vector<bool> m(static_cast<std::size_t>(w) * h, false), tmp = m;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			tmp[static_cast<std::size_t>(y) * w + x] = (g.readPixel(x, y).objectId != 0u);
		}
	}
	using mitiru::render::clampCoord;
	std::vector<bool> hpass(tmp.size(), false);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			for (int d = -radius; d <= radius && !hpass[static_cast<std::size_t>(y) * w + x]; ++d)
			{
				if (tmp[static_cast<std::size_t>(y) * w + clampCoord(x + d, w)])
				{
					hpass[static_cast<std::size_t>(y) * w + x] = true;
				}
			}
		}
	}
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			for (int d = -radius; d <= radius && !m[static_cast<std::size_t>(y) * w + x]; ++d)
			{
				if (hpass[static_cast<std::size_t>(clampCoord(y + d, h)) * w + x])
				{
					m[static_cast<std::size_t>(y) * w + x] = true;
				}
			}
		}
	}
	return m;
}

/// @brief 物体マスクを radius px 収縮した内部マスク（シルエット帯=disocclusion を除外）。
[[nodiscard]] inline std::vector<bool> erodedObjectMask(
	const mitiru::render::GBuffer& g, int radius)
{
	const int w = g.width(), h = g.height();
	using mitiru::render::clampCoord;
	std::vector<bool> obj(static_cast<std::size_t>(w) * h, false);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			obj[static_cast<std::size_t>(y) * w + x] = (g.readPixel(x, y).objectId != 0u);
		}
	}
	std::vector<bool> out(obj.size(), false);
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			bool all = true;
			for (int dy = -radius; dy <= radius && all; ++dy)
			{
				for (int dx = -radius; dx <= radius && all; ++dx)
				{
					all = obj[static_cast<std::size_t>(clampCoord(y + dy, h)) * w
					          + clampCoord(x + dx, w)];
				}
			}
			out[static_cast<std::size_t>(y) * w + x] = all;
		}
	}
	return out;
}

/// @brief RPE（再投影測光誤差）: 自分の MV で前フレームのクリーン画像を引いた残差。
/// @details RPE = mean_{p∈mask} | cur(p) − prev(p − vel(p)) |。MV が「提示した運動」と
///          一致していれば、残差は陰影変化分だけになる。tick MV のような不整合は
///          ここに直接現れる。mask は物体内部（eroded）で disocclusion を除外する。
[[nodiscard]] inline double reprojectionPhotometricError(
	const std::vector<float>& cur, const std::vector<float>& prev,
	const mitiru::render::GBuffer& g, const std::vector<bool>& mask)
{
	const int w = g.width(), h = g.height();
	double sum = 0.0;
	std::size_t n = 0;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const std::size_t p = static_cast<std::size_t>(y) * w + x;
			if (!mask[p]) { continue; }
			const auto& px = g.readPixel(x, y);
			const float sx = static_cast<float>(x) - px.velocity.x;
			const float sy = static_cast<float>(y) - px.velocity.y;
			for (int c = 0; c < 3; ++c)
			{
				sum += std::abs(cur[p * 3 + c] - rpBilinear(prev, w, h, sx, sy, c));
			}
			n += 3;
		}
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

/// @brief マスク内限定の平均絶対差（RGB、マスクは画素単位）。
[[nodiscard]] inline double meanAbsDiffMasked(const std::vector<float>& a,
                                              const std::vector<float>& b,
                                              const std::vector<bool>& mask)
{
	double sum = 0.0;
	std::size_t n = 0;
	for (std::size_t p = 0; p < mask.size(); ++p)
	{
		if (!mask[p]) { continue; }
		for (int c = 0; c < 3; ++c)
		{
			sum += std::abs(a[p * 3 + c] - b[p * 3 + c]);
		}
		n += 3;
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

/// @brief 物体画素の平均 |velocity| [px]（JUD はこれの frame 間分散として呼び出し側で計算）。
[[nodiscard]] inline double meanObjectSpeed(const mitiru::render::GBuffer& g)
{
	const int w = g.width(), h = g.height();
	double sum = 0.0;
	std::size_t n = 0;
	for (int y = 0; y < h; ++y)
	{
		for (int x = 0; x < w; ++x)
		{
			const auto& px = g.readPixel(x, y);
			if (px.objectId == 0u) { continue; }
			sum += std::sqrt(px.velocity.x * px.velocity.x + px.velocity.y * px.velocity.y);
			++n;
		}
	}
	return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

} // namespace research
