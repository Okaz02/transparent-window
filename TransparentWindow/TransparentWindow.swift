// TransparentWindow.swift
// 画面越しに景色が見える「透明な窓」試作。
//
// 考え方（任意の係数は使わない）:
//   目の位置 E（TrueDepth）と、実寸の画面矩形上の画素 P を結ぶ視線が
//   床平面・保存済み点群と交わる場所を計算して描く。
//   - 床: 視線と床平面の交点を背面カメラ画像へ投影して色を拾う（ホモグラフィー）
//   - 点: ARKit rawFeaturePoints を世界座標で事前に保存しておき、
//         目を原点とするオフアクシス投影で描く（今見えていなくても描ける）
//   - 任意: Depth Anything V2 Small (Core ML) があれば、AI逆深度を
//         ARKitの点でメートルに合わせて密な点も描く
//
// 前提: 縦向き固定 / iOS 16+ / TrueDepth搭載機 / LiDAR不要
// Xcodeの新規iOSアプリ（SwiftUI）の ContentView.swift をこれで置き換える。
// Info.plist に NSCameraUsageDescription が必要（README参照）。

import SwiftUI
import ARKit
import MetalKit
import simd
import CoreML
import Vision
import CoreMotion

// MARK: - 較正（機種ごとにここを直す）

enum Calibration {
    /// 画面の実寸 [mm]（縦向き: 幅 × 高さ）。
    /// iOSに物理サイズを返す公開APIは無いので、nativeBounds（px）と
    /// 機種の公表PPIから計算する。表に無い解像度は iPhone 17e の値を使う。
    /// 17e: 1170×2532 px / 460 ppi → 64.6 × 139.8 mm
    static var screenSizeMM: (width: Float, height: Float) {
        let native = UIScreen.main.nativeBounds.size
        let w = Float(min(native.width, native.height))
        let h = Float(max(native.width, native.height))
        let ppiTable: [String: Float] = [
            "1170x2532": 460, // 12/12 Pro/13/13 Pro/14/16e/17e
            "1284x2778": 458, // 12 Pro Max/13 Pro Max/14 Plus
            "1179x2556": 460, // 14 Pro/15/15 Pro/16
            "1290x2796": 460, // 14 Pro Max/15 Plus/15 Pro Max/16 Plus
            "1206x2622": 460, // 16 Pro/17
            "1320x2868": 460, // 16 Pro Max
            "1125x2436": 458, // X/XS/11 Pro
            "1242x2688": 458, // XS Max/11 Pro Max
            "828x1792": 326,  // XR/11
            "1080x2340": 476, // 12 mini/13 mini
        ]
        let ppi = ppiTable["\(Int(w))x\(Int(h))"] ?? 460
        return (w / ppi * 25.4, h / ppi * 25.4)
    }
    static var screenWidthMM: Float { screenSizeMM.width }
    static var screenHeightMM: Float { screenSizeMM.height }
    /// 背面カメラから見た画面中心の位置 [mm]。
    /// x: 右が正 / y: 上が正 / z: 画面側（使用者側）が正。
    /// カメラは画面中心から数十mmずれている。ここが合わないと全体がずれる。
    /// 初期値は「カメラが画面の右上寄り」という仮定の概算。要実測。
    static let screenCenterFromCameraMM = SIMD3<Float>(-25, -60, 8)
    /// capturedImage の向き。色が鏡像になったら .landscapeLeft に変える。
    static let capturedImageOrientation: UIInterfaceOrientation = .landscapeRight
    /// 任意のAI深度モデル名（.mlmodelc をアプリに入れた場合）。無ければ無効。
    static let depthModelName = "DepthAnythingV2Small"
}

// MARK: - 小道具

extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}
func vec4(_ v: SIMD3<Float>, _ w: Float) -> SIMD4<Float> {
    SIMD4(v.x, v.y, v.z, w)
}
extension simd_float4x4 {
    var translation: SIMD3<Float> { columns.3.xyz }
    var right: SIMD3<Float> { simd_normalize(columns.0.xyz) }
    var up: SIMD3<Float> { simd_normalize(columns.1.xyz) }
    var towardViewer: SIMD3<Float> { simd_normalize(columns.2.xyz) }
}

/// 4点対応からホモグラフィー (3x3, 列優先) を解く。
/// src, dst とも正規化座標 [0,1]。解けなければ nil。
func homography(src: [SIMD2<Float>], dst: [SIMD2<Float>]) -> simd_float3x3? {
    guard src.count == 4, dst.count == 4 else { return nil }
    // 未知数 h0..h7 (h8=1)。各対応で2式。
    var a = [[Float]](repeating: [Float](repeating: 0, count: 9), count: 8)
    for i in 0..<4 {
        let x = src[i].x, y = src[i].y, u = dst[i].x, v = dst[i].y
        a[2 * i]     = [x, y, 1, 0, 0, 0, -u * x, -u * y, u]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, v]
    }
    // ガウス消去（部分ピボット）
    for col in 0..<8 {
        var pivot = col
        for r in col..<8 where abs(a[r][col]) > abs(a[pivot][col]) { pivot = r }
        if abs(a[pivot][col]) < 1e-9 { return nil }
        a.swapAt(col, pivot)
        let d = a[col][col]
        for j in col..<9 { a[col][j] /= d }
        for r in 0..<8 where r != col {
            let f = a[r][col]
            if f != 0 { for j in col..<9 { a[r][j] -= f * a[col][j] } }
        }
    }
    let h = (0..<8).map { a[$0][8] }
    return simd_float3x3(columns: (
        SIMD3(h[0], h[3], h[6]),
        SIMD3(h[1], h[4], h[7]),
        SIMD3(h[2], h[5], 1)))
}

// MARK: - ポイント保存

struct StoredPoint {
    var position: SIMD3<Float>   // 世界座標 [m]
    var color: SIMD3<Float>      // 0..1
    var count: Int               // 観測回数
    var lastSeen: TimeInterval
}

/// ARKitの特徴点をIDごとに世界座標で蓄積する。
/// スマホの向きによって今見えていない点も、保存済みなら描画に使える。
final class PointStore {
    private(set) var points: [UInt64: StoredPoint] = [:]
    let maxPoints = 60_000
    /// これより古い点は消す（動く物の幽霊対策）。事前保存を長く効かせたい場合は伸ばす。
    var maxAge: TimeInterval = 180

    func reset() { points.removeAll() }
    var count: Int { points.count }

    func update(id: UInt64, position: SIMD3<Float>, color: SIMD3<Float>?,
                now: TimeInterval) {
        if var p = points[id] {
            let dist = simd_distance(p.position, position)
            if dist > 0.25 && p.count >= 3 {
                // 同じIDで大きく跳んだら外れ値として捨てる
                p.lastSeen = now
                points[id] = p
                return
            }
            let alpha = 1.0 / Float(min(p.count + 1, 20))
            p.position += (position - p.position) * alpha
            if let color { p.color += (color - p.color) * alpha }
            p.count += 1
            p.lastSeen = now
            points[id] = p
        } else {
            points[id] = StoredPoint(position: position,
                                     color: color ?? SIMD3(0.8, 0.8, 0.8),
                                     count: 1, lastSeen: now)
        }
    }

    func prune(now: TimeInterval) {
        points = points.filter { now - $0.value.lastSeen <= maxAge }
        if points.count > maxPoints {
            let sorted = points.sorted { $0.value.lastSeen > $1.value.lastSeen }
            points = Dictionary(uniqueKeysWithValues: Array(sorted.prefix(maxPoints)))
        }
    }

    /// 描画用バッファ（位置xyz + 色rgb、Float×6/点）
    func makeVertexData() -> [Float] {
        var data: [Float] = []
        data.reserveCapacity(points.count * 6)
        for p in points.values {
            data += [p.position.x, p.position.y, p.position.z,
                     p.color.x, p.color.y, p.color.z]
        }
        return data
    }
}

// MARK: - 1フレーム分の幾何

struct WindowGeometry {
    var eye: SIMD3<Float>            // 目の位置（世界座標）
    var screenCenter: SIMD3<Float>
    var screenRight: SIMD3<Float>    // 画面右方向（単位）
    var screenUp: SIMD3<Float>       // 画面上方向（単位）
    var halfWidth: Float             // 画面半幅 [m]
    var halfHeight: Float            // 画面半高 [m]
    var floorY: Float?               // 床平面の高さ（世界座標y）
    var floorCenter: SIMD3<Float>    // 検出済み床の中心
    var floorAxisX: SIMD3<Float>
    var floorAxisZ: SIMD3<Float>
    var floorHalfExtent: SIMD2<Float>
    var floorHomography: simd_float3x3?    // 画面正規化座標 -> カメラ画像正規化座標
    var infinityHomography: simd_float3x3? // 同（無限遠方向）
    var mvp: simd_float4x4           // 目原点オフアクシス投影 × ビュー

    /// 画面正規化座標 (x:右, y:下, 0..1) の画素位置（世界座標）
    func screenPoint(_ s: SIMD2<Float>) -> SIMD3<Float> {
        screenCenter
            + screenRight * ((s.x - 0.5) * 2 * halfWidth)
            + screenUp * ((0.5 - s.y) * 2 * halfHeight)
    }
}

/// 目を原点とし、画面矩形を窓とするオフアクシス投影行列（Metal用、深度0..1）。
func offAxisMVP(eye: SIMD3<Float>, center: SIMD3<Float>,
                right: SIMD3<Float>, up: SIMD3<Float>,
                halfWidth: Float, halfHeight: Float) -> simd_float4x4 {
    let normal = simd_normalize(simd_cross(right, up)) // 使用者側を向く
    let rel = eye - center
    let ex = simd_dot(rel, right)
    let ey = simd_dot(rel, up)
    let ez = max(simd_dot(rel, normal), 0.05)
    let n: Float = 0.02, f: Float = 60
    let l = (-halfWidth - ex) * n / ez
    let r = (halfWidth - ex) * n / ez
    let b = (-halfHeight - ey) * n / ez
    let t = (halfHeight - ey) * n / ez
    // 投影（列優先）
    let p = simd_float4x4(columns: (
        SIMD4(2 * n / (r - l), 0, 0, 0),
        SIMD4(0, 2 * n / (t - b), 0, 0),
        SIMD4((r + l) / (r - l), (t + b) / (t - b), f / (n - f), -1),
        SIMD4(0, 0, f * n / (n - f), 0)))
    // ビュー: 行が right / up / normal、原点は目
    let v = simd_float4x4(columns: (
        SIMD4(right.x, up.x, normal.x, 0),
        SIMD4(right.y, up.y, normal.y, 0),
        SIMD4(right.z, up.z, normal.z, 0),
        SIMD4(-simd_dot(right, eye), -simd_dot(up, eye),
              -simd_dot(normal, eye), 1)))
    return p * v
}

// MARK: - ARセッション管理

final class WindowSession: NSObject, ARSessionDelegate, ObservableObject {
    let session = ARSession()
    let store = PointStore()
    @Published var hud = "起動中…"
    @Published var faceDetected = false
    /// 画面中心オフセットの微調整 [mm]（較正用、保存される）
    @Published var offsetAdjustXMM: Double =
        UserDefaults.standard.double(forKey: "offsetAdjustXMM") {
        didSet { UserDefaults.standard.set(offsetAdjustXMM, forKey: "offsetAdjustXMM") }
    }
    @Published var offsetAdjustYMM: Double =
        UserDefaults.standard.double(forKey: "offsetAdjustYMM") {
        didSet { UserDefaults.standard.set(offsetAdjustYMM, forKey: "offsetAdjustYMM") }
    }

    private(set) var geometry: WindowGeometry?
    private(set) var capturedImage: CVPixelBuffer?
    private var smoothedEye: SIMD3<Float>?
    private var eyeVelocity = SIMD3<Float>(repeating: 0)
    private var lastEyeTime: TimeInterval = 0
    private var lastPrune: TimeInterval = 0
    private let depthAI = DepthAI()
    let motion = MotionMonitor()
    private var prevCameraPos: SIMD3<Float>?
    private var prevCameraTime: TimeInterval = 0
    private var cameraVelocity = SIMD3<Float>(repeating: 0)
    private var trackingText = ""
    private(set) var densePoints: [Float] = []   // AI深度の密な点（位置+色）
    private var depthInfo = ""

    func start() {
        let config = ARWorldTrackingConfiguration()
        config.planeDetection = [.horizontal]
        config.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsUserFaceTracking {
            config.userFaceTrackingEnabled = true
        }
        session.delegate = self
        session.run(config)
        motion.start()
    }

    func resetPoints() { store.reset() }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = frame.timestamp
        capturedImage = frame.capturedImage
        updatePointStore(frame: frame, now: now)
        if now - lastPrune > 5 { store.prune(now: now); lastPrune = now }
        geometry = makeGeometry(frame: frame, now: now)
        depthAI.process(frame: frame, store: store) { [weak self] dense, info in
            self?.densePoints = dense
            self?.depthInfo = info
        }
        DispatchQueue.main.async { [weak self] in self?.updateHUD(frame: frame) }
    }

    // MARK: 特徴点の保存

    private func updatePointStore(frame: ARFrame, now: TimeInterval) {
        guard let cloud = frame.rawFeaturePoints else { return }
        let sampler = ColorSampler(pixelBuffer: frame.capturedImage)
        let size = frame.camera.imageResolution
        for (id, pos) in zip(cloud.identifiers, cloud.points) {
            var color: SIMD3<Float>?
            let projected = frame.camera.projectPoint(
                pos, orientation: Calibration.capturedImageOrientation,
                viewportSize: size)
            if projected.x >= 0, projected.y >= 0,
               projected.x < size.width, projected.y < size.height {
                color = sampler?.sample(u: Float(projected.x / size.width),
                                        v: Float(projected.y / size.height))
            }
            store.update(id: id, position: pos, color: color, now: now)
        }
    }

    // MARK: 幾何の組み立て

    private func makeGeometry(frame: ARFrame, now: TimeInterval) -> WindowGeometry {
        let cam = frame.camera.transform
        // ARKitのカメラ軸は横向き（landscape）基準: x=画像右, y=画像上。
        // 縦向きで持つと画像右は画面下、画像上は画面右を向くので、
        // 画面の右/上はカメラ軸から90度回して取る。
        var right = cam.up, up = -cam.right, normal = cam.towardViewer
        let offset = (Calibration.screenCenterFromCameraMM
            + SIMD3<Float>(Float(offsetAdjustXMM), Float(offsetAdjustYMM), 0)) / 1000
        var center = cam.translation
            + right * offset.x + up * offset.y + normal * offset.z
        // スマホの速度を推定し、表示時刻（約16ms先）の画面姿勢へ外挿する。
        // 回転はジャイロ（モーションセンサー）、並進はARKit姿勢の差分。
        if let prev = prevCameraPos, now > prevCameraTime {
            let dt = Float(now - prevCameraTime)
            let v = (cam.translation - prev) / max(dt, 0.001)
            cameraVelocity += (v - cameraVelocity) * min(1, dt * 10)
        }
        prevCameraPos = cam.translation
        prevCameraTime = now
        let horizon: Float = 0.016
        center += cameraVelocity * horizon
        let omega = motion.rotationRate // デバイス座標 [rad/s]
        let omegaWorld = right * omega.x + up * omega.y + normal * omega.z
        let speed = simd_length(omegaWorld)
        if speed > 0.01 {
            let q = simd_quatf(angle: speed * horizon, axis: omegaWorld / speed)
            right = q.act(right); up = q.act(up); normal = q.act(normal)
        }
        switch frame.camera.trackingState {
        case .normal: trackingText = "追跡正常"
        case .limited(let reason): trackingText = "追跡制限 \(reason)"
        case .notAvailable: trackingText = "追跡不可"
        }
        let halfW = Calibration.screenWidthMM / 2000
        let halfH = Calibration.screenHeightMM / 2000

        // 目の位置: 両目の中点。取れなければ画面中心から30cm手前を仮定。
        var eye = center + normal * 0.30
        var detected = false
        if let face = frame.anchors.compactMap({ $0 as? ARFaceAnchor }).first {
            let left = (face.transform * face.leftEyeTransform).translation
            let rightEye = (face.transform * face.rightEyeTransform).translation
            let raw = (left + rightEye) / 2
            if let prev = smoothedEye, now > lastEyeTime {
                let dt = Float(now - lastEyeTime)
                let alpha = min(1, dt * 18)          // 平滑化（約55ms時定数）
                let newEye = prev + (raw - prev) * alpha
                eyeVelocity = (newEye - prev) / max(dt, 0.001)
                smoothedEye = newEye
            } else {
                smoothedEye = raw
                eyeVelocity = .zero
            }
            lastEyeTime = now
            // 表示までの遅延ぶん（約16ms）だけ外挿する
            eye = (smoothedEye ?? raw) + eyeVelocity * 0.016
            detected = true
        }
        DispatchQueue.main.async { [weak self] in self?.faceDetected = detected }

        // 床: カメラより下にある水平面のうち一番低いもの
        let planes = frame.anchors.compactMap { $0 as? ARPlaneAnchor }
            .filter { $0.alignment == .horizontal }
        let floor = planes
            .filter { $0.transform.translation.y < cam.translation.y - 0.2 }
            .min { $0.transform.translation.y < $1.transform.translation.y }

        var g = WindowGeometry(
            eye: eye, screenCenter: center, screenRight: right, screenUp: up,
            halfWidth: halfW, halfHeight: halfH,
            floorY: floor?.transform.translation.y,
            floorCenter: floor.map {
                ($0.transform * SIMD4($0.center.x, $0.center.y, $0.center.z, 1)).xyz
            } ?? .zero,
            floorAxisX: floor?.transform.right ?? SIMD3(1, 0, 0),
            floorAxisZ: floor?.transform.towardViewer ?? SIMD3(0, 0, 1),
            floorHalfExtent: floor.map {
                SIMD2(Float($0.planeExtent.width), Float($0.planeExtent.height)) / 2
            } ?? .zero,
            floorHomography: nil, infinityHomography: nil,
            mvp: offAxisMVP(eye: eye, center: center, right: right, up: up,
                            halfWidth: halfW, halfHeight: halfH))

        // ホモグラフィー: 画面上の4点 -> 床/無限遠の点 -> カメラ画像座標
        let size = frame.camera.imageResolution
        func imageUV(_ world: SIMD3<Float>) -> SIMD2<Float> {
            let p = frame.camera.projectPoint(
                world, orientation: Calibration.capturedImageOrientation,
                viewportSize: size)
            return SIMD2(Float(p.x / size.width), Float(p.y / size.height))
        }
        let corners: [SIMD2<Float>] = [
            SIMD2(0.02, 0.02), SIMD2(0.98, 0.02),
            SIMD2(0.98, 0.98), SIMD2(0.02, 0.98)]
        g.infinityHomography = homography(
            src: corners,
            dst: corners.map { s in
                let dir = g.screenPoint(s) - eye
                return imageUV(eye + dir * 20)
            })
        if let floorY = g.floorY {
            // 床に当たる下寄りの4点で解く（上端は床に当たらないことがある）
            let samples: [SIMD2<Float>] = [
                SIMD2(0.05, 0.60), SIMD2(0.95, 0.60),
                SIMD2(0.95, 0.95), SIMD2(0.05, 0.95)]
            var dst: [SIMD2<Float>] = []
            var ok = true
            for s in samples {
                let p = g.screenPoint(s)
                let dir = p - eye
                if dir.y >= -1e-5 { ok = false; break }
                let t = (floorY - eye.y) / dir.y
                if t <= 0 { ok = false; break }
                dst.append(imageUV(eye + dir * t))
            }
            if ok { g.floorHomography = homography(src: samples, dst: dst) }
        }
        return g
    }

    private func updateHUD(frame: ARFrame) {
        guard let g = geometry else { return }
        let rel = g.eye - g.screenCenter
        let normal = simd_normalize(simd_cross(g.screenRight, g.screenUp))
        let ex = simd_dot(rel, g.screenRight) * 1000
        let ey = simd_dot(rel, g.screenUp) * 1000
        let ez = simd_dot(rel, normal) * 1000
        hud = String(
            format: "保存点 %d / 顔 %@ / 目 x%.0f y%.0f 距離%.0fmm / 床 %@ / %@%@",
            store.count, faceDetected ? "検出" : "未検出（仮定位置）",
            ex, ey, ez,
            g.floorY == nil ? "未検出" : "検出",
            trackingText,
            depthInfo.isEmpty ? "" : " / " + depthInfo)
    }
}

// MARK: - カメラ画像からの色サンプリング（YCbCr）

final class ColorSampler {
    private let buffer: CVPixelBuffer
    init?(pixelBuffer: CVPixelBuffer) {
        guard CVPixelBufferGetPlaneCount(pixelBuffer) >= 2 else { return nil }
        buffer = pixelBuffer
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
    }
    deinit { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

    func sample(u: Float, v: Float) -> SIMD3<Float>? {
        let w = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let h = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let x = min(max(Int(u * Float(w)), 0), w - 1)
        let y = min(max(Int(v * Float(h)), 0), h - 1)
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let cBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)
        else { return nil }
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let yv = Float(yBase.load(fromByteOffset: y * yStride + x,
                                  as: UInt8.self)) / 255
        let cx = min(x / 2, CVPixelBufferGetWidthOfPlane(buffer, 1) - 1)
        let cy = min(y / 2, CVPixelBufferGetHeightOfPlane(buffer, 1) - 1)
        let cb = Float(cBase.load(fromByteOffset: cy * cStride + cx * 2,
                                  as: UInt8.self)) / 255 - 0.5
        let cr = Float(cBase.load(fromByteOffset: cy * cStride + cx * 2 + 1,
                                  as: UInt8.self)) / 255 - 0.5
        // BT.709 フルレンジ近似
        return SIMD3(
            min(max(yv + 1.5748 * cr, 0), 1),
            min(max(yv - 0.1873 * cb - 0.4681 * cr, 0), 1),
            min(max(yv + 1.8556 * cb, 0), 1))
    }
}

// MARK: - 任意: Depth Anything V2 Small で密な深度
//
// モデルがアプリに入っていなければ何もしない。
// AIの相対逆深度 d に対して 1/z = a*d + b を、ARKitの保存点で
// ロバスト回帰してメートル深度に直す（AIに全部任せないための物差し）。

final class DepthAI {
    private var model: VNCoreMLModel?
    private var busy = false
    private var lastRun: TimeInterval = 0
    private let queue = DispatchQueue(label: "depthai", qos: .userInitiated)

    init() {
        if let url = Bundle.main.url(forResource: Calibration.depthModelName,
                                     withExtension: "mlmodelc"),
           let ml = try? MLModel(contentsOf: url),
           let vn = try? VNCoreMLModel(for: ml) {
            model = vn
        }
    }

    var isAvailable: Bool { model != nil }

    func process(frame: ARFrame, store: PointStore,
                 completion: @escaping ([Float], String) -> Void) {
        guard let model, !busy, frame.timestamp - lastRun > 0.2 else { return }
        busy = true
        lastRun = frame.timestamp
        let image = frame.capturedImage
        let camera = frame.camera
        let stored = Array(store.points.values)
        queue.async { [weak self] in
            defer { self?.busy = false }
            let request = VNCoreMLRequest(model: model)
            request.imageCropAndScaleOption = .scaleFill
            let handler = VNImageRequestHandler(cvPixelBuffer: image, options: [:])
            guard (try? handler.perform([request])) != nil,
                  let obs = request.results?.first as? VNCoreMLFeatureValueObservation,
                  let array = obs.featureValue.multiArrayValue
            else { return }
            let (dense, info) = Self.makeDensePoints(
                depth: array, camera: camera, stored: stored, image: image)
            DispatchQueue.main.async { completion(dense, info) }
        }
    }

    /// MLMultiArray から逆深度を取り出す（形状 [1,1,H,W] / [H,W] 等に対応）
    private static func depthGrid(_ array: MLMultiArray)
        -> (values: [Float], width: Int, height: Int)? {
        let shape = array.shape.map { $0.intValue }
        guard shape.count >= 2 else { return nil }
        let h = shape[shape.count - 2], w = shape[shape.count - 1]
        let strides = array.strides.map { $0.intValue }
        var values = [Float](repeating: 0, count: w * h)
        let offset = strides.dropLast(2).reduce(0) { $0 + $1 * 0 }
        for y in 0..<h {
            for x in 0..<w {
                let idx = offset + y * strides[strides.count - 2]
                    + x * strides[strides.count - 1]
                values[y * w + x] = array[idx].floatValue
            }
        }
        return (values, w, h)
    }

    private static func makeDensePoints(
        depth array: MLMultiArray, camera: ARCamera,
        stored: [StoredPoint], image: CVPixelBuffer
    ) -> ([Float], String) {
        guard let grid = depthGrid(array) else { return ([], "") }
        let (d, dw, dh) = grid
        func sampleD(u: Float, v: Float) -> Float {
            let x = min(max(Int(u * Float(dw)), 0), dw - 1)
            let y = min(max(Int(v * Float(dh)), 0), dh - 1)
            return d[y * dw + x]
        }
        // 物差し: 保存点をカメラ画像へ投影し、(AI逆深度, 1/実深度) の組を作る
        let size = camera.imageResolution
        let camPos = camera.transform.translation
        let camForward = -camera.transform.towardViewer
        var pairs: [(Float, Float)] = []
        for p in stored {
            let rel = p.position - camPos
            let z = simd_dot(rel, camForward)
            guard z > 0.2, z < 15 else { continue }
            let proj = camera.projectPoint(
                p.position, orientation: Calibration.capturedImageOrientation,
                viewportSize: size)
            guard proj.x >= 0, proj.y >= 0,
                  proj.x < size.width, proj.y < size.height else { continue }
            let ai = sampleD(u: Float(proj.x / size.width),
                             v: Float(proj.y / size.height))
            if ai.isFinite { pairs.append((ai, 1 / z)) }
        }
        guard pairs.count >= 30, let (a, b, residual) = robustLineFit(pairs)
        else { return ([], "AI深度: 物差し不足") }

        // 密な点を生成（4画素おき）。画素 -> カメラレイ -> 世界座標。
        // レイは保存点と同じ投影の逆向きとして、画面方向ではなく
        // カメラの右/上軸と画角から近似するのではなく、
        // projectPoint の逆写像を2点で求める代わりに intrinsics を使う。
        let k = camera.intrinsics
        let fx = k.columns.0.x, fy = k.columns.1.y
        let cx = k.columns.2.x, cy = k.columns.2.y
        let imgW = Float(size.width), imgH = Float(size.height)
        let sampler = ColorSampler(pixelBuffer: image)
        var dense: [Float] = []
        let stride = 4
        for gy in Swift.stride(from: 0, to: dh, by: stride) {
            for gx in Swift.stride(from: 0, to: dw, by: stride) {
                let ai = d[gy * dw + gx]
                let invZ = a * ai + b
                guard invZ > 0.05 else { continue }
                let z = 1 / invZ
                guard z < 20 else { continue }
                // 正規化座標 -> 画像画素 -> カメラ座標（センサ向き）
                let u = (Float(gx) + 0.5) / Float(dw)
                let v = (Float(gy) + 0.5) / Float(dh)
                let px = u * imgW, py = v * imgH
                // センサ座標系: x右, y下, z前方。ARKitカメラ座標へは
                // 向きの回転が要るため、ここでは近似として
                // カメラ右/上軸にセンサ軸を対応させる（縦向き前提の近似）。
                // 正確化する場合は projectPoint の逆写像に置き換える。
                let local = SIMD3((px - cx) / fx * z,
                                  -(py - cy) / fy * z, -z)
                let world = (camera.transform
                    * SIMD4(local.x, local.y, local.z, 1)).xyz
                let c = sampler?.sample(u: u, v: v) ?? SIMD3(0.7, 0.7, 0.7)
                dense += [world.x, world.y, world.z, c.x, c.y, c.z]
            }
        }
        let info = String(format: "AI深度 a=%.3f b=%.3f 残差%.3f 点%d",
                          a, b, residual, dense.count / 6)
        return (dense, info)
    }

    /// y = a*x + b のロバスト回帰（残差の大きい組を捨てて再計算）
    private static func robustLineFit(_ pairs: [(Float, Float)])
        -> (a: Float, b: Float, residual: Float)? {
        var current = pairs
        var result: (Float, Float, Float)?
        for _ in 0..<3 {
            let n = Float(current.count)
            guard n >= 10 else { break }
            let mx = current.reduce(0) { $0 + $1.0 } / n
            let my = current.reduce(0) { $0 + $1.1 } / n
            var sxx: Float = 0, sxy: Float = 0
            for (x, y) in current { sxx += (x - mx) * (x - mx); sxy += (x - mx) * (y - my) }
            guard sxx > 1e-9 else { return nil }
            let a = sxy / sxx, b = my - a * mx
            let residuals = current.map { abs($0.1 - (a * $0.0 + b)) }
            let sorted = residuals.sorted()
            let median = sorted[sorted.count / 2]
            result = (a, b, median)
            let threshold = max(median * 3, 0.02)
            current = zip(current, residuals)
                .filter { $0.1 <= threshold }.map { $0.0 }
        }
        return result
    }
}

// MARK: - モーションセンサー（表示時刻への姿勢予測）
//
// 顔・目の位置を世界座標にする変換そのものは ARKit がやっている。
// ARKitのワールドトラッキングは背面カメラ映像とモーションセンサー
// （ジャイロ+加速度計）のVIOでスマホの姿勢を求め、
// userFaceTrackingEnabled の顔アンカーは世界座標で返ってくる。
// 別途モーションセンサーが要るのは、フレーム取得から表示までの
// 遅延ぶんスマホの姿勢を外挿するときと、重力方向の確認。
// 位置そのものは加速度の二重積分では出せない（ドリフトする）ので、
// 位置はARKit、回転の予測はジャイロ、という分担にする。

final class MotionMonitor {
    private let manager = CMMotionManager()
    private(set) var rotationRate = SIMD3<Float>(repeating: 0) // デバイス座標 [rad/s]
    private(set) var gravity = SIMD3<Float>(0, -1, 0)          // デバイス座標
    var angularSpeed: Float { simd_length(rotationRate) }

    func start() {
        guard manager.isDeviceMotionAvailable else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 100.0
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let self, let motion else { return }
            let r = motion.rotationRate
            self.rotationRate = SIMD3(Float(r.x), Float(r.y), Float(r.z))
            let g = motion.gravity
            self.gravity = SIMD3(Float(g.x), Float(g.y), Float(g.z))
        }
    }
}

// MARK: - Metal描画

struct Uniforms {
    var mvp: simd_float4x4
    var eye: SIMD4<Float>
    var center: SIMD4<Float>
    var right: SIMD4<Float>
    var up: SIMD4<Float>
    var halfSizeFloor: SIMD4<Float>  // 半幅, 半高, 床y, 床あり(0/1)
    var floorCenter: SIMD4<Float>
    var floorAxisX: SIMD4<Float>
    var floorAxisZ: SIMD4<Float>
    var floorExtent: SIMD4<Float>    // 半幅, 半奥行き, 拡張量, 点サイズ係数
    var floorH: simd_float3x3
    var infinityH: simd_float3x3
}

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float4x4 mvp;
    float4 eye; float4 center; float4 right; float4 up;
    float4 halfSizeFloor;
    float4 floorCenter; float4 floorAxisX; float4 floorAxisZ;
    float4 floorExtent;
    float3x3 floorH; float3x3 infinityH;
};

struct QuadOut {
    float4 position [[position]];
    float2 s; // 画面正規化座標 (x右, y下)
};
vertex QuadOut quadVertex(uint vid [[vertex_id]]) {
    float2 p[4] = {float2(-1,-1), float2(1,-1), float2(-1,1), float2(1,1)};
    QuadOut out;
    out.position = float4(p[vid], 0.999, 1.0);
    out.s = float2(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
    return out;
}

struct FragOut {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

float3 sampleCamera(texture2d<float> texY, texture2d<float> texCbCr,
                    sampler samp, float2 uv) {
    float y = texY.sample(samp, uv).r;
    float2 cbcr = texCbCr.sample(samp, uv).rg - 0.5;
    return clamp(float3(y + 1.5748 * cbcr.y,
                        y - 0.1873 * cbcr.x - 0.4681 * cbcr.y,
                        y + 1.8556 * cbcr.x), 0.0, 1.0);
}

fragment FragOut quadFragment(QuadOut in [[stage_in]],
                              constant Uniforms &u [[buffer(0)]],
                              texture2d<float> texY [[texture(0)]],
                              texture2d<float> texCbCr [[texture(1)]]) {
    constexpr sampler samp(address::clamp_to_edge, filter::linear);
    float3 eye = u.eye.xyz;
    float3 p = u.center.xyz
        + u.right.xyz * ((in.s.x - 0.5) * 2.0 * u.halfSizeFloor.x)
        + u.up.xyz * ((0.5 - in.s.y) * 2.0 * u.halfSizeFloor.y);
    float3 dir = p - eye;
    FragOut out;
    bool hitFloor = false;
    float3 floorPoint = float3(0);
    if (u.halfSizeFloor.w > 0.5 && dir.y < -1e-5) {
        float t = (u.halfSizeFloor.z - eye.y) / dir.y;
        if (t > 0.0) {
            floorPoint = eye + dir * t;
            float3 rel = floorPoint - u.floorCenter.xyz;
            float lx = dot(rel, u.floorAxisX.xyz);
            float lz = dot(rel, u.floorAxisZ.xyz);
            hitFloor = abs(lx) <= u.floorExtent.x + u.floorExtent.z
                    && abs(lz) <= u.floorExtent.y + u.floorExtent.z
                    && length(rel) < 10.0;
        }
    }
    if (hitFloor) {
        float3 q = u.floorH * float3(in.s, 1.0);
        float2 uv = q.xy / q.z;
        if (all(uv >= 0.0) && all(uv <= 1.0)) {
            out.color = float4(sampleCamera(texY, texCbCr, samp, uv), 1.0);
        } else {
            // カメラに映っていない床は0.5m格子で示す（穴の可視化）
            float2 g = abs(fract(floorPoint.xz / 0.5) - 0.5);
            float line = step(0.46, max(g.x, g.y));
            out.color = float4(mix(float3(0.25,0.22,0.18),
                                   float3(0.9,0.8,0.5), line), 1.0);
        }
        float4 clip = u.mvp * float4(floorPoint, 1.0);
        out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    } else {
        float3 q = u.infinityH * float3(in.s, 1.0);
        float2 uv = q.xy / q.z;
        if (all(uv >= 0.0) && all(uv <= 1.0)) {
            out.color = float4(sampleCamera(texY, texCbCr, samp, uv), 1.0);
        } else {
            out.color = float4(0.05, 0.06, 0.09, 1.0);
        }
        out.depth = 0.999;
    }
    return out;
}

struct PointIn {
    float3 position [[attribute(0)]];
    float3 color [[attribute(1)]];
};
struct PointOut {
    float4 position [[position]];
    float3 color;
    float size [[point_size]];
};
vertex PointOut pointVertex(PointIn in [[stage_in]],
                            constant Uniforms &u [[buffer(0)]]) {
    PointOut out;
    out.position = u.mvp * float4(in.position, 1.0);
    out.color = in.color;
    float dist = max(length(in.position - u.eye.xyz), 0.05);
    out.size = clamp(u.floorExtent.w * 0.006 / dist, 1.0, 28.0);
    return out;
}
fragment float4 pointFragment(PointOut in [[stage_in]],
                              float2 pc [[point_coord]]) {
    if (dot(pc - 0.5, pc - 0.5) > 0.25) discard_fragment();
    return float4(in.color, 1.0);
}
"""

final class Renderer: NSObject, MTKViewDelegate {
    weak var session: WindowSession?
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var quadPipeline: MTLRenderPipelineState?
    private var pointPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var textureCache: CVMetalTextureCache?

    init?(session: WindowSession) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        self.session = session
        self.device = device
        self.queue = queue
        super.init()
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
        buildPipelines()
    }

    private func buildPipelines() {
        guard let library = try? device.makeLibrary(source: shaderSource,
                                                    options: nil)
        else { return }
        let quadDesc = MTLRenderPipelineDescriptor()
        quadDesc.vertexFunction = library.makeFunction(name: "quadVertex")
        quadDesc.fragmentFunction = library.makeFunction(name: "quadFragment")
        quadDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        quadDesc.depthAttachmentPixelFormat = .depth32Float
        quadPipeline = try? device.makeRenderPipelineState(descriptor: quadDesc)

        let pointDesc = MTLRenderPipelineDescriptor()
        pointDesc.vertexFunction = library.makeFunction(name: "pointVertex")
        pointDesc.fragmentFunction = library.makeFunction(name: "pointFragment")
        pointDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        pointDesc.depthAttachmentPixelFormat = .depth32Float
        let layout = MTLVertexDescriptor()
        layout.attributes[0].format = .float3
        layout.attributes[0].offset = 0
        layout.attributes[0].bufferIndex = 0
        layout.attributes[1].format = .float3
        layout.attributes[1].offset = 12
        layout.attributes[1].bufferIndex = 0
        layout.layouts[0].stride = 24
        pointDesc.vertexDescriptor = layout
        pointPipeline = try? device.makeRenderPipelineState(descriptor: pointDesc)

        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .lessEqual
        depthDesc.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depthDesc)
    }

    private func makeTexture(_ buffer: CVPixelBuffer, format: MTLPixelFormat,
                             plane: Int) -> MTLTexture? {
        guard let cache = textureCache else { return nil }
        var cvTexture: CVMetalTexture?
        let w = CVPixelBufferGetWidthOfPlane(buffer, plane)
        let h = CVPixelBufferGetHeightOfPlane(buffer, plane)
        let status = CVMetalTextureCacheCreateTextureFromImage(
            nil, cache, buffer, nil, format, w, h, plane, &cvTexture)
        guard status == kCVReturnSuccess, let cvTexture else { return nil }
        return CVMetalTextureGetTexture(cvTexture)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let session, let g = session.geometry,
              let drawable = view.currentDrawable,
              let passDesc = view.currentRenderPassDescriptor,
              let commandBuffer = queue.makeCommandBuffer()
        else { return }
        passDesc.colorAttachments[0].loadAction = .clear
        passDesc.colorAttachments[0].clearColor =
            MTLClearColor(red: 0.05, green: 0.06, blue: 0.09, alpha: 1)
        passDesc.depthAttachment.loadAction = .clear
        passDesc.depthAttachment.clearDepth = 1.0
        guard let encoder = commandBuffer.makeRenderCommandEncoder(
            descriptor: passDesc) else { return }

        let normal = simd_normalize(simd_cross(g.screenRight, g.screenUp))
        let ez = max(simd_dot(g.eye - g.screenCenter, normal), 0.05)
        let pointScale = Float(view.drawableSize.height) * ez / (2 * g.halfHeight)
        var uniforms = Uniforms(
            mvp: g.mvp,
            eye: vec4(g.eye, 1), center: vec4(g.screenCenter, 1),
            right: vec4(g.screenRight, 0), up: vec4(g.screenUp, 0),
            halfSizeFloor: SIMD4(g.halfWidth, g.halfHeight,
                                 g.floorY ?? 0, g.floorY == nil ? 0 : 1),
            floorCenter: vec4(g.floorCenter, 1),
            floorAxisX: vec4(g.floorAxisX, 0),
            floorAxisZ: vec4(g.floorAxisZ, 0),
            floorExtent: SIMD4(g.floorHalfExtent.x, g.floorHalfExtent.y,
                               0.4, pointScale),
            floorH: g.floorHomography ?? matrix_identity_float3x3,
            infinityH: g.infinityHomography ?? matrix_identity_float3x3)

        encoder.setDepthStencilState(depthState)
        // 床 + 背景
        if let quadPipeline {
            encoder.setRenderPipelineState(quadPipeline)
            encoder.setFragmentBytes(&uniforms,
                                     length: MemoryLayout<Uniforms>.stride,
                                     index: 0)
            if let image = session.capturedImage,
               let texY = makeTexture(image, format: .r8Unorm, plane: 0),
               let texCbCr = makeTexture(image, format: .rg8Unorm, plane: 1) {
                encoder.setFragmentTexture(texY, index: 0)
                encoder.setFragmentTexture(texCbCr, index: 1)
            }
            encoder.drawPrimitives(type: .triangleStrip,
                                   vertexStart: 0, vertexCount: 4)
        }
        // 保存点 + AI密点
        if let pointPipeline {
            var vertices = session.store.makeVertexData()
            vertices += session.densePoints
            if !vertices.isEmpty,
               let buffer = device.makeBuffer(
                bytes: vertices,
                length: vertices.count * MemoryLayout<Float>.stride,
                options: .storageModeShared) {
                encoder.setRenderPipelineState(pointPipeline)
                encoder.setVertexBuffer(buffer, offset: 0, index: 0)
                encoder.setVertexBytes(&uniforms,
                                       length: MemoryLayout<Uniforms>.stride,
                                       index: 0)
                encoder.drawPrimitives(type: .point, vertexStart: 0,
                                       vertexCount: vertices.count / 6)
            }
        }
        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

// MARK: - SwiftUI

struct MetalView: UIViewRepresentable {
    let session: WindowSession
    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.preferredFramesPerSecond = 60
        view.delegate = context.coordinator
        return view
    }
    func updateUIView(_ view: MTKView, context: Context) {}
    func makeCoordinator() -> Renderer {
        guard let renderer = Renderer(session: session) else {
            fatalError("Metalが使えない端末です")
        }
        return renderer
    }
}

struct ContentView: View {
    @StateObject private var session = WindowSession()
    var body: some View {
        ZStack(alignment: .bottom) {
            MetalView(session: session)
                .ignoresSafeArea()
            VStack(spacing: 8) {
                Text(session.hud)
                    .font(.footnote.monospaced())
                    .multilineTextAlignment(.center)
                HStack {
                    Text("横 \(session.offsetAdjustXMM, specifier: "%.0f")mm")
                    Slider(value: $session.offsetAdjustXMM, in: -30...30, step: 1)
                }
                HStack {
                    Text("縦 \(session.offsetAdjustYMM, specifier: "%.0f")mm")
                    Slider(value: $session.offsetAdjustYMM, in: -30...30, step: 1)
                }
                Button("保存点をリセット") { session.resetPoints() }
                    .buttonStyle(.bordered)
            }
            .padding(10)
            .background(.black.opacity(0.55))
            .foregroundStyle(.white)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .padding()
        }
        .onAppear { session.start() }
    }
}

@main
struct TransparentWindowApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}
