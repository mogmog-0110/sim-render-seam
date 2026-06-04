/// @file TestSimRenderSeam.cpp
/// @brief 物理×描画の継ぎ目 研究ハーネス (M1)
/// @details docs/sim-render-seam-research.md。30Hz 固定ステップの sim 状態列を
///          144Hz の表示列で提示し、3 方式を同一 sim 列上で比較する:
///            A: 最新値提示（現 GameLoop 相当）         → ジャダー
///            B: 補間提示 + tick MV（業界の実情）       → TAA ゴースト（MV の大きさが
///               1 tick 分 ≒ 表示間隔の ~4.8 倍で過大）
///            C: 補間提示 + 提示 MV（提案: prevMesh に「前回表示した状態」を渡す）
///          指標: MVE（C を真値とした velocity 差 [px]）/ GHO（参照 TAA 出力 vs
///          クリーン提示の乖離）/ JUD（物体画素平均速度の frame 間分散）。
///          すべて決定的（sim 列は全条件で同一の解析値）。

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

#include <mitiru/render/Camera3D.hpp>
#include <mitiru/render/DeferredPipeline.hpp>
#include <mitiru/render/GBuffer.hpp>
#include <mitiru/render/Mesh.hpp>
#include <mitiru/render/RenderTexture.hpp>
#include <mitiru/render/Scene3D.hpp>

#include "ResearchPresentationOps.hpp"

using namespace mitiru::render;

namespace
{
constexpr int W = 208, H = 208;
constexpr float kSimHz = 30.0f, kDispHz = 144.0f;
constexpr float kH = 1.0f / kSimHz;          // sim 刻み
constexpr float kD = 1.0f / kDispHz;         // 表示刻み
constexpr int kDisplayFrames = 90;           // 約 0.63 秒
constexpr float kOmega = 10.0f;              // バー角速度 [rad/s]（信号を強く）

/// @brief 細長バーを角度 theta で回した sim 状態メッシュを作る。
[[nodiscard]] Mesh makeBar(float theta)
{
	Mesh base = Mesh::createCube(1.0f);
	std::vector<Vertex3D> verts = base.vertices();
	const float c = std::cos(theta), s = std::sin(theta);
	for (auto& v : verts)
	{
		sgc::Vec3f p{v.position.x * 2.4f, v.position.y * 0.18f, v.position.z * 0.18f};
		v.position = {p.x * c + p.z * s, p.y, -p.x * s + p.z * c};
		const sgc::Vec3f n = v.normal;
		v.normal = {n.x * c + n.z * s, n.y, -n.x * s + n.z * c};
	}
	Mesh m;
	m.setVertices(std::move(verts));
	m.setIndices(base.indices());
	return m;
}

/// @brief 提示メッシュを 1 条件ぶん描画して GBuffer を返す（コピー）。
[[nodiscard]] GBuffer renderPresented(DeferredPipeline& pipe,
                                      const Mesh& presented, const Mesh* prevMesh)
{
	Scene3D scene;
	Scene3D::RenderObject o;
	o.mesh = &presented;
	o.prevMesh = prevMesh;
	o.material.diffuse = {0.95f, 0.55f, 0.25f, 1.0f};
	o.nodeId = 1;
	scene.addObject(o);

	Camera3D cam;
	cam.setPosition({0.0f, 1.2f, -5.0f});
	cam.setTarget({0.0f, 0.0f, 0.0f});
	cam.setFov(1.047f);

	RenderTexture rt(W, H);
	pipe.render(scene, cam, rt);
	return pipe.gBuffer(); // 値コピー（次の条件の render で上書きされるため）
}

[[nodiscard]] double variance(const std::vector<double>& v)
{
	if (v.empty()) { return 0.0; }
	double mean = 0.0;
	for (double x : v) { mean += x; }
	mean /= static_cast<double>(v.size());
	double var = 0.0;
	for (double x : v) { var += (x - mean) * (x - mean); }
	return var / static_cast<double>(v.size());
}
} // namespace

TEST_CASE("SimRenderSeam: M1 — 30Hz sim を 144Hz 表示する 3 方式の MVE/GHO/JUD 比較",
          "[seam][research]")
{
	// Arrange: sim 状態列（決定的・全条件共通）。
	const int kTicks = static_cast<int>(kDisplayFrames * kD / kH) + 3;
	std::vector<Mesh> S;
	S.reserve(static_cast<std::size_t>(kTicks));
	for (int k = 0; k < kTicks; ++k)
	{
		S.push_back(makeBar(kOmega * kH * static_cast<float>(k)));
	}

	auto pipeA = std::make_unique<DeferredPipeline>();
	auto pipeB = std::make_unique<DeferredPipeline>();
	auto pipeC = std::make_unique<DeferredPipeline>();
	pipeA->initialize(W, H, {16, 20.0f, 0.1f, 100.0f});
	pipeB->initialize(W, H, {16, 20.0f, 0.1f, 100.0f});
	pipeC->initialize(W, H, {16, 20.0f, 0.1f, 100.0f});

	research::CpuTaa taaA, taaB, taaC;
	Mesh prevPresentedA, prevPresentedC;
	bool hasPrev = false;

	double mveA = 0.0, mveB = 0.0;
	double ghoA = 0.0, ghoB = 0.0, ghoC = 0.0;
	double rpeA = 0.0, rpeB = 0.0, rpeC = 0.0;
	std::vector<float> prevCleanA, prevCleanB, prevCleanC;
	std::vector<double> spdA, spdB, spdC;
	int measured = 0;
	constexpr int kWarmup = 12;

	// Act: 表示フレームを進める。
	for (int n = 0; n < kDisplayFrames; ++n)
	{
		const float tau = kD * static_cast<float>(n);
		const int k = static_cast<int>(tau / kH);
		const float alpha = (tau - kH * static_cast<float>(k)) / kH;

		// 提示状態
		const Mesh latest = S[static_cast<std::size_t>(k)];                       // A
		const Mesh interp = research::lerpMesh(S[static_cast<std::size_t>(k)],
			S[static_cast<std::size_t>(k + 1)], alpha);                            // B/C
		const Mesh tickPrev = (k > 0)
			? research::lerpMesh(S[static_cast<std::size_t>(k - 1)],
				S[static_cast<std::size_t>(k)], alpha)
			: S[0];                                                                // B 用: 1 tick 過去の提示

		// C を先に描く（その velocity が MVE の真値）
		const GBuffer gC = renderPresented(*pipeC, interp,
			hasPrev ? &prevPresentedC : nullptr);
		const GBuffer gB = renderPresented(*pipeB, interp, (n > 0) ? &tickPrev : nullptr);
		const GBuffer gA = renderPresented(*pipeA, latest,
			hasPrev ? &prevPresentedA : nullptr);

		// シェード + 参照 TAA
		const std::vector<float> cleanA = research::shadeFlat(gA);
		const std::vector<float> cleanB = research::shadeFlat(gB);
		const std::vector<float> cleanC = research::shadeFlat(gC);
		const std::vector<float> outA = taaA.resolve(cleanA, gA);
		const std::vector<float> outB = taaB.resolve(cleanB, gB);
		const std::vector<float> outC = taaC.resolve(cleanC, gC);

		if (n >= kWarmup)
		{
			// GHO（参考値）: 物体近傍（膨張 6px）の TAA 出力 vs クリーン。
			// disocclusion スミアが支配的で B/C 差は出にくい（M1 で判明）→ 主指標は RPE。
			const std::vector<bool> nearMask = research::dilatedObjectMask(gC, 6);
			mveA += research::motionVectorError(gA, gC);
			mveB += research::motionVectorError(gB, gC);
			ghoA += research::meanAbsDiffMasked(outA, cleanA, nearMask);
			ghoB += research::meanAbsDiffMasked(outB, cleanB, nearMask);
			ghoC += research::meanAbsDiffMasked(outC, cleanC, nearMask);
			// RPE（主指標）: 物体内部（収縮 3px、disocclusion 除外）で
			// 「自分の MV による再投影残差」を測る。MV と提示運動の不整合が直接出る。
			if (!prevCleanA.empty())
			{
				const std::vector<bool> inA = research::erodedObjectMask(gA, 3);
				const std::vector<bool> inB = research::erodedObjectMask(gB, 3);
				const std::vector<bool> inC = research::erodedObjectMask(gC, 3);
				rpeA += research::reprojectionPhotometricError(cleanA, prevCleanA, gA, inA);
				rpeB += research::reprojectionPhotometricError(cleanB, prevCleanB, gB, inB);
				rpeC += research::reprojectionPhotometricError(cleanC, prevCleanC, gC, inC);
			}
			spdA.push_back(research::meanObjectSpeed(gA));
			spdB.push_back(research::meanObjectSpeed(gB));
			spdC.push_back(research::meanObjectSpeed(gC));
			++measured;
		}

		prevCleanA = cleanA;
		prevCleanB = cleanB;
		prevCleanC = cleanC;
		prevPresentedA = latest;
		prevPresentedC = interp;
		hasPrev = true;
	}

	const int rpeMeasured = measured - 1; // 初回は prevClean 無し
	mveA /= measured; mveB /= measured;
	ghoA /= measured; ghoB /= measured; ghoC /= measured;
	rpeA /= rpeMeasured; rpeB /= rpeMeasured; rpeC /= rpeMeasured;
	const double judA = variance(spdA), judB = variance(spdB), judC = variance(spdC);

	UNSCOPED_INFO("MVE [px]: A=" << mveA << "  B(tick MV)=" << mveB << "  (C=真値=0)");
	UNSCOPED_INFO("RPE(主) : A=" << rpeA << "  B=" << rpeB << "  C=" << rpeC);
	UNSCOPED_INFO("GHO(参考): A=" << ghoA << "  B=" << ghoB << "  C=" << ghoC
		<< "  ※disocclusion 支配で B/C 差は出ない（M1 の知見）");
	UNSCOPED_INFO("JUD     : A=" << judA << "  B=" << judB << "  C=" << judC);
	UNSCOPED_INFO("RPE 改善 (C vs B) = " << ((rpeB - rpeC) / rpeB * 100.0) << " %");

	// Assert: 方向性（詳細な閾値は M2 で確定）。
	REQUIRE(mveB > 1.0);          // tick MV は表示運動と大きく食い違う
	REQUIRE(rpeC < rpeB * 0.5);   // 提示 MV は再投影残差を半分未満に
	REQUIRE(judA > judC * 2.0);   // 最新値提示はジャダー（速度分散）が大きい
}
