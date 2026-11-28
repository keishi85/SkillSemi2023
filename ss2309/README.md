# スキルゼミ課題 SS2309

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名：Aruco Markerを用いたリアルタイム距離測定

氏名：金子慧士

## 開発環境

- Windows 11
- Visual Studio 2022

## 実行方法

- % ビルドとデバッグ

### 使い方
1. ss2309内のcalibration.pyを用いてカメラの内部パラメータを測定する
- 使用するカメラを用いて内部交点が9列×6行のチェスボードを撮影し、JPEG画像を `Camera/` に置く
- 様々な角度, 場所でカリブレーションを完了させてください

2. Visual Studio からアプリケーションの起動
3. Aruco markerを定規に貼り付け，定規の先端を軸にしてpivot運動させる（10枚撮影，10回’キャリブレーション’を押す）
4. 'キャリブレーション完了'が表示される
5. 計測モードで基準となる点を撮影（pivot運動での軸）
6. '計測開始'から基準となる点からの距離を計測


### 注意
- キャリブレーションを再度行う場合は’再測定’を押してください

## English

### Real-time distance measurement with an ArUco marker

The Windows app was developed on Windows 11 with Visual Studio 2022.

1. Photograph a chessboard with 9 × 6 internal corners from several positions and angles. Put the JPEGs in `Camera/` and run `python3 calibration.py` in this folder to estimate the camera intrinsics.
2. Open [the solution](ArucoPointer/ArucoPointer.sln) in Visual Studio, build it and start debugging.
3. Attach an ArUco marker to a ruler. Keeping the tip fixed, pivot the ruler and click **キャリブレーション** (Calibration) once per pose for ten poses.
4. When **キャリブレーション完了** (Calibration complete) appears, switch to measurement mode and capture the reference point with the ruler tip.
5. Click **計測開始** (Start measurement) to measure the distance from that reference point. Click **再測定** (Measure again) to recalibrate.
