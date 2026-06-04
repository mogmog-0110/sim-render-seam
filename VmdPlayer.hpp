#pragma once

// ── 研究側 VMD モーション再生（エンジン外・デモ専用）──
//
// VMD (MMD モーション) を読み、MMD ボーン名 → Alicia VRM ノード名へマップし、
// ノード階層からワールドポーズ palette を組んで #23 の skinVertices に流す。
//   - VMD は 30fps キーフレーム。補間は線形 + quaternion nlerp（ベジェは未対応）。
//   - 座標変換: MMD は左手系 → glTF 右手系。pos=(x,y,-z)*0.08, quat=(-x,-y,z,w)。
//   - 脚 IK（足ＩＫ）は未対応 — FK キーが入っていれば動く。腕・体幹が主対象。
//   - ボーン名は Shift-JIS → UTF-8 変換（Win32 CP932）。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <sgc/math/Mat4.hpp>
#include <sgc/math/Vec3.hpp>
#include <sgc/math/Vec4.hpp>

#include <mitiru/render/GltfTypes.hpp>
#include <mitiru/render/Skinning.hpp>
#include <mitiru/render/Vertex3D.hpp>

namespace vmd
{

// ── quaternion 小物（xyzw、sgc::Vec4f に格納）──
inline sgc::Vec4f qMul(const sgc::Vec4f& a, const sgc::Vec4f& b)
{
	return {
		a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
		a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
		a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
		a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

inline sgc::Vec4f qNlerp(const sgc::Vec4f& a, sgc::Vec4f b, float t)
{
	const float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
	if (dot < 0.0f) { b = {-b.x, -b.y, -b.z, -b.w}; }
	sgc::Vec4f r = {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
	                a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
	const float len = std::sqrt(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
	if (len < 1e-8f) { return {0, 0, 0, 1}; }
	return {r.x / len, r.y / len, r.z / len, r.w / len};
}

inline sgc::Mat4f qToMat(const sgc::Vec4f& q)
{
	const float x = q.x, y = q.y, z = q.z, w = q.w;
	sgc::Mat4f m = sgc::Mat4f::identity();
	m.m[0][0] = 1 - 2 * (y * y + z * z); m.m[0][1] = 2 * (x * y - w * z); m.m[0][2] = 2 * (x * z + w * y);
	m.m[1][0] = 2 * (x * y + w * z); m.m[1][1] = 1 - 2 * (x * x + z * z); m.m[1][2] = 2 * (y * z - w * x);
	m.m[2][0] = 2 * (x * z - w * y); m.m[2][1] = 2 * (y * z + w * x); m.m[2][2] = 1 - 2 * (x * x + y * y);
	return m;
}

// ── VMD 読み込み ──
struct VmdKey
{
	std::uint32_t frame = 0;
	sgc::Vec3f    pos{0, 0, 0};   // glTF 右手系へ変換済み（MMD 単位 ×0.08 で m）
	sgc::Vec4f    rot{0, 0, 0, 1};
	std::uint8_t  bez[4][4] = {{20, 20, 107, 107}, {20, 20, 107, 107},
	                           {20, 20, 107, 107}, {20, 20, 107, 107}};
	// ベジェ補間制御点 [X,Y,Z,R][x1,y1,x2,y2] (0-127)。このキーへ向かう区間に適用。
};

struct VmdMorphKey
{
	std::uint32_t frame = 0;
	float         weight = 0.0f;
};

struct VmdMotion
{
	std::unordered_map<std::string, std::vector<VmdKey>> tracks;       // UTF-8 ボーン名 → 昇順キー列
	std::unordered_map<std::string, std::vector<VmdMorphKey>> morphs;  // 表情モーフ（適用はエンジン #24 待ち）
	std::uint32_t maxFrame = 0;
};

// VMD ベジェ: P0=(0,0), P3=(1,1), P1/P2 は 0-127 正規化。x→y を Newton 法で評価。
inline float bezierY(const std::uint8_t bz[4], float x)
{
	const float x1 = bz[0] / 127.0f, y1 = bz[1] / 127.0f;
	const float x2 = bz[2] / 127.0f, y2 = bz[3] / 127.0f;
	if (bz[0] == bz[1] && bz[2] == bz[3]) { return x; } // 線形 (既定 20,20,107,107)
	float t = x;
	for (int i = 0; i < 8; ++i)
	{
		const float omt = 1.0f - t;
		const float xt = 3 * omt * omt * t * x1 + 3 * omt * t * t * x2 + t * t * t;
		const float dx = 3 * omt * omt * x1 + 6 * omt * t * (x2 - x1) + 3 * t * t * (1.0f - x2);
		if (dx < 1e-6f) { break; }
		t = std::clamp(t - (xt - x) / dx, 0.0f, 1.0f);
	}
	const float omt = 1.0f - t;
	return 3 * omt * omt * t * y1 + 3 * omt * t * t * y2 + t * t * t;
}

inline std::string sjisToUtf8(const char* s, std::size_t maxLen)
{
	std::size_t n = 0;
	while (n < maxLen && s[n] != '\0') { ++n; }
	if (n == 0) { return {}; }
	wchar_t wbuf[64] = {};
	const int wn = MultiByteToWideChar(932, 0, s, static_cast<int>(n), wbuf, 63);
	if (wn <= 0) { return {}; }
	char ubuf[128] = {};
	const int un = WideCharToMultiByte(CP_UTF8, 0, wbuf, wn, ubuf, 127, nullptr, nullptr);
	return std::string(ubuf, static_cast<std::size_t>(std::max(un, 0)));
}

constexpr float kMmdToMeter = 0.08f; // 1 MMD unit ≈ 8cm（慣例値）
constexpr float kAPoseRad = 35.0f * 3.14159265f / 180.0f; // MMD 標準 A ポーズの腕下げ角

inline bool loadVmd(const std::filesystem::path& path, VmdMotion& out)
{
	std::ifstream f(path, std::ios::binary);
	if (!f) { std::printf("vmd: open failed: %s\n", path.u8string().c_str()); return false; }
	char header[30] = {};
	f.read(header, 30);
	if (std::strncmp(header, "Vocaloid Motion Data 0002", 25) != 0)
	{
		std::printf("vmd: bad header\n");
		return false;
	}
	f.seekg(20, std::ios::cur); // モデル名
	std::uint32_t count = 0;
	f.read(reinterpret_cast<char*>(&count), 4);
	for (std::uint32_t i = 0; i < count; ++i)
	{
		char name[15];
		std::uint32_t frame;
		float p[3], q[4];
		std::uint8_t interp[64];
		f.read(name, 15);
		f.read(reinterpret_cast<char*>(&frame), 4);
		f.read(reinterpret_cast<char*>(p), 12);
		f.read(reinterpret_cast<char*>(q), 16);
		f.read(reinterpret_cast<char*>(interp), 64);
		if (!f) { std::printf("vmd: truncated at %u/%u\n", i, count); return false; }
		VmdKey k;
		k.frame = frame;
		// MMD 左手系 → glTF 右手系。Z 反転（-z）だとモデルが背を向けた（実機確認）ので
		// X 反転（= Z反転 + Y180°回転と等価）を採用: pos=(-x,y,z), quat=(x,-y,-z,w)。
		k.pos = {-p[0] * kMmdToMeter, p[1] * kMmdToMeter, p[2] * kMmdToMeter};
		k.rot = {q[0], -q[1], -q[2], q[3]};
		// 補間制御点: チャネルごとに 16 バイトストライド、各点 4 バイトおき。
		for (int c = 0; c < 4; ++c)
		{
			for (int e = 0; e < 4; ++e) { k.bez[c][e] = interp[c * 16 + e * 4]; }
		}
		out.tracks[sjisToUtf8(name, 15)].push_back(k);
		out.maxFrame = std::max(out.maxFrame, frame);
	}
	// 表情モーフ section（bone の直後）: name[15] + frame + weight。
	std::uint32_t morphCount = 0;
	f.read(reinterpret_cast<char*>(&morphCount), 4);
	if (f)
	{
		for (std::uint32_t i = 0; i < morphCount; ++i)
		{
			char name[15];
			VmdMorphKey mk;
			f.read(name, 15);
			f.read(reinterpret_cast<char*>(&mk.frame), 4);
			f.read(reinterpret_cast<char*>(&mk.weight), 4);
			if (!f) { break; }
			out.morphs[sjisToUtf8(name, 15)].push_back(mk);
			out.maxFrame = std::max(out.maxFrame, mk.frame);
		}
		for (auto& [n3, keys] : out.morphs)
		{
			std::sort(keys.begin(), keys.end(),
			          [](const VmdMorphKey& a, const VmdMorphKey& b) { return a.frame < b.frame; });
		}
	}
	for (auto& [n, keys] : out.tracks)
	{
		std::sort(keys.begin(), keys.end(),
		          [](const VmdKey& a, const VmdKey& b) { return a.frame < b.frame; });
	}
	std::printf("vmd: %u bone keys / %zu bones / %u morph keys / %zu morphs / %u frames (%.1fs)\n",
	            count, out.tracks.size(), morphCount, out.morphs.size(),
	            out.maxFrame, out.maxFrame / 30.0);
	std::fflush(stdout);
	return true;
}

// frame（連続値・ループ済み）でトラックを標本化。
inline VmdKey sampleTrack(const std::vector<VmdKey>& keys, float frame)
{
	if (keys.empty()) { return {}; }
	if (frame <= static_cast<float>(keys.front().frame)) { return keys.front(); }
	if (frame >= static_cast<float>(keys.back().frame)) { return keys.back(); }
	// 上界二分探索
	auto it = std::upper_bound(keys.begin(), keys.end(), frame,
	                           [](float f, const VmdKey& k) { return f < static_cast<float>(k.frame); });
	const VmdKey& b = *it;
	const VmdKey& a = *(it - 1);
	const float span = static_cast<float>(b.frame - a.frame);
	const float t = span > 0 ? (frame - static_cast<float>(a.frame)) / span : 0.0f;
	// チャネル別ベジェ（X/Y/Z/回転）— 区間の補間カーブは後側キー b が持つ。
	const float tx = bezierY(b.bez[0], t), ty = bezierY(b.bez[1], t);
	const float tz = bezierY(b.bez[2], t), tr = bezierY(b.bez[3], t);
	VmdKey r;
	r.pos = {a.pos.x + (b.pos.x - a.pos.x) * tx, a.pos.y + (b.pos.y - a.pos.y) * ty,
	         a.pos.z + (b.pos.z - a.pos.z) * tz};
	r.rot = qNlerp(a.rot, b.rot, tr);
	return r;
}

// ── MMD ボーン名 → VRM(Alicia) ノード名 ──
// センター/グルーブ/下半身 は Hips に合成するため特別扱い（applyPose 内）。
inline const std::unordered_map<std::string, std::string>& mmdToVrmMap()
{
	static const std::unordered_map<std::string, std::string> map = {
		{"上半身", "Spine"},      {"上半身2", "Spine1"},
		{"首", "Neck"},           {"頭", "Head"},
		{"左肩", "LeftShoulder"}, {"右肩", "RightShoulder"},
		{"左腕", "LeftArm"},      {"右腕", "RightArm"},
		{"左ひじ", "LeftForeArm"},{"右ひじ", "RightForeArm"},
		{"左手首", "LeftHand"},   {"右手首", "RightHand"},
		{"左足", "LeftUpLeg"},    {"右足", "RightUpLeg"},
		{"左ひざ", "LeftLeg"},    {"右ひざ", "RightLeg"},
		{"左足首", "LeftFoot"},   {"右足首", "RightFoot"},
		{"左つま先", "LeftToeBase"}, {"右つま先", "RightToeBase"},
	};
	return map;
}

// ── リグ: VRM ノード階層 + スキン + メッシュごとの束縛 ──
struct MeshChunk
{
	std::size_t vertFirst = 0;   // マージ済み頂点配列内の開始
	std::size_t vertCount = 0;
	int         skinIndex = -1;  // GltfSceneData::skins の添字（Alicia は mesh i → skin i）
	std::vector<mitiru::render::SkinVertexBinding> binding;
};

struct Rig
{
	std::vector<mitiru::render::GltfNode>     nodes;
	std::vector<mitiru::render::GltfSkinData> skins;
	std::vector<MeshChunk>                    chunks;
	std::unordered_map<std::string, int>      nodeByName;
	// 正規化（バインドポーズ bbox → 高さ 2.4・中心原点）。スキン後の頂点に適用する。
	sgc::Vec3f normCenter{0, 0, 0};
	float      normScale = 1.0f;

	void buildIndex()
	{
		for (int i = 0; i < static_cast<int>(nodes.size()); ++i) { nodeByName[nodes[i].name] = i; }
	}
};

// t 秒の VMD ポーズで base（バインドポーズ・未正規化）を変形し、正規化して out へ。
// rig.chunks の範囲外（非スキン頂点）は base のまま正規化のみ。
inline void poseModel(const Rig& rig, const VmdMotion& motion, double tSec,
                      const std::vector<mitiru::render::Vertex3D>& base,
                      std::vector<mitiru::render::Vertex3D>& out)
{
	namespace mr = mitiru::render;
	const float frame = motion.maxFrame > 0
		? static_cast<float>(std::fmod(tSec * 30.0, static_cast<double>(motion.maxFrame)))
		: 0.0f;

	// 1) ノードごとのアニメ局所 TRS（バインドに VMD の差分を合成）
	const std::size_t n = rig.nodes.size();
	std::vector<sgc::Vec3f> locT(n);
	std::vector<sgc::Vec4f> locR(n);
	for (std::size_t i = 0; i < n; ++i)
	{
		locT[i] = rig.nodes[i].translation;
		locR[i] = rig.nodes[i].rotation;
	}
	auto applyTrack = [&](const char* mmdName, int nodeIdx, bool addPos)
	{
		auto it = motion.tracks.find(mmdName);
		if (it == motion.tracks.end() || nodeIdx < 0) { return; }
		const VmdKey k = sampleTrack(it->second, frame);
		if (addPos)
		{
			locT[static_cast<std::size_t>(nodeIdx)].x += k.pos.x;
			locT[static_cast<std::size_t>(nodeIdx)].y += k.pos.y;
			locT[static_cast<std::size_t>(nodeIdx)].z += k.pos.z;
		}
		locR[static_cast<std::size_t>(nodeIdx)] =
			qMul(locR[static_cast<std::size_t>(nodeIdx)], k.rot);
	};
	auto nodeOf = [&](const char* vrmName) -> int
	{
		auto it = rig.nodeByName.find(vrmName);
		return it != rig.nodeByName.end() ? it->second : -1;
	};
	// センター → グルーブ → 下半身 の順で Hips に積む（MMD の親子順と同じ）
	const int hips = nodeOf("Hips");
	applyTrack("センター", hips, true);
	applyTrack("グルーブ", hips, true);
	applyTrack("下半身", hips, false);
	for (const auto& [mmd, vrm] : mmdToVrmMap()) { applyTrack(mmd.c_str(), nodeOf(vrm.c_str()), false); }
	// 両目: MMD は単一ボーンが左右の視線を駆動 → eye_L/eye_R 双方に同じ回転を適用。
	applyTrack("両目", nodeOf("eye_L"), false);
	applyTrack("両目", nodeOf("eye_R"), false);

	if (motion.tracks.empty()) { /* バインド表示時は補正しない */ }
	else
	// A/T ポーズ・リターゲット: MMD 標準モデルは腕が約 35° 下がった A ポーズでバインド、
	// Alicia VRM は T ポーズ。腕に Δ=rotZ(±35°) を後置し、子（ひじ・手首）は Δ⁻¹ q Δ で
	// フレームを合わせる（全フレームがワールド軸揃いなのでこれで整合する）。
	{
		const float a = kAPoseRad;
		auto rotZ = [](float rad) -> sgc::Vec4f {
			return {0, 0, std::sin(rad * 0.5f), std::cos(rad * 0.5f)};
		};
		auto conj = [](const sgc::Vec4f& q) -> sgc::Vec4f { return {-q.x, -q.y, -q.z, q.w}; };
		const struct { const char* arm; const char* fore; const char* hand; float sign; } sides[] = {
			{"LeftArm", "LeftForeArm", "LeftHand", +1.0f},
			{"RightArm", "RightForeArm", "RightHand", -1.0f},
		};
		for (const auto& s : sides)
		{
			const sgc::Vec4f d = rotZ(s.sign * a);
			const sgc::Vec4f di = conj(d);
			const int iArm = nodeOf(s.arm), iFore = nodeOf(s.fore), iHand = nodeOf(s.hand);
			if (iArm >= 0)  { locR[(std::size_t)iArm] = qMul(locR[(std::size_t)iArm], d); }
			if (iFore >= 0) { locR[(std::size_t)iFore] = qMul(qMul(di, locR[(std::size_t)iFore]), d); }
			if (iHand >= 0) { locR[(std::size_t)iHand] = qMul(qMul(di, locR[(std::size_t)iHand]), d); }
		}
	}

	// 2) ワールドポーズ（親→子。親 index が後ろに来る可能性に備え再帰メモ化）
	std::vector<sgc::Mat4f> world(n);
	std::vector<std::uint8_t> done(n, 0);
	auto computeWorld = [&](auto&& self, int i) -> const sgc::Mat4f&
	{
		auto ui = static_cast<std::size_t>(i);
		if (done[ui]) { return world[ui]; }
		sgc::Mat4f local = sgc::Mat4f::translation(locT[ui]) * qToMat(locR[ui])
		                 * sgc::Mat4f::scaling(rig.nodes[ui].scale);
		const int p = rig.nodes[ui].parent;
		world[ui] = (p >= 0) ? self(self, p) * local : local;
		done[ui] = 1;
		return world[ui];
	};
	for (int i = 0; i < static_cast<int>(n); ++i) { computeWorld(computeWorld, i); }

	// 3) スキンごとの palette → メッシュチャンクごとに skinVertices（#23b）
	out = base;
	std::vector<std::vector<sgc::Mat4f>> palettes(rig.skins.size());
	for (std::size_t s = 0; s < rig.skins.size(); ++s)
	{
		const auto& sk = rig.skins[s];
		palettes[s].resize(sk.joints.size());
		for (std::size_t j = 0; j < sk.joints.size(); ++j)
		{
			palettes[s][j] = world[static_cast<std::size_t>(sk.joints[j])];
		}
	}
	std::vector<mr::Vertex3D> chunkBase;
	for (const auto& c : rig.chunks)
	{
		if (c.skinIndex < 0 || c.skinIndex >= static_cast<int>(rig.skins.size())) { continue; }
		if (c.binding.size() != c.vertCount) { continue; }
		chunkBase.assign(base.begin() + static_cast<std::ptrdiff_t>(c.vertFirst),
		                 base.begin() + static_cast<std::ptrdiff_t>(c.vertFirst + c.vertCount));
		const auto skinned = mr::skinVertices(
			chunkBase, c.binding,
			rig.skins[static_cast<std::size_t>(c.skinIndex)].inverseBindMatrices,
			palettes[static_cast<std::size_t>(c.skinIndex)]);
		std::copy(skinned.begin(), skinned.end(),
		          out.begin() + static_cast<std::ptrdiff_t>(c.vertFirst));
	}

	// 4) 正規化（中心原点・高さ 2.4 相当）。法線は一様スケールなので不変。
	for (auto& v : out)
	{
		v.position = {(v.position.x - rig.normCenter.x) * rig.normScale,
		              (v.position.y - rig.normCenter.y) * rig.normScale,
		              (v.position.z - rig.normCenter.z) * rig.normScale};
	}
}

} // namespace vmd
