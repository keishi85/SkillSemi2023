# Skill Seminar 2023 / スキルゼミ 2023

[日本語](#日本語) | [English](#english)

---

## 日本語

> 区分：大学の研究室（スキルゼミ）

研究室内で出題された課題のコードです。課題は1週間に1題ほど出題されました。C++、Python、C#を使い、プログラミングの基礎から医用画像処理、深層学習、アプリ開発までを扱っています。

### 課題一覧

| フォルダ | テーマ | 言語・主な技術 | 内容 |
|---|---|---|---|
| [ss2301-01](ss2301-01) | 任意個数の最小値関数 | C++ | 任意の個数の引数から最小値を求める |
| [ss2301-02](ss2301-02) | 英文キャピタライズ | C++ | 英単語の先頭を大文字に変換。除外する単語はファイルで指定可能 |
| [ss2301-03](ss2301-03) | テキスト・バイナリ識別 | C++ | ファイルがテキストかバイナリかを判定する |
| [ss2302-01](ss2302-01) | 画像の切り抜きと余白追加 | Python | グレースケール画像の cropping / padding。基点を5種類から指定可能 |
| [ss2302-02](ss2302-02) | RPGの自動バトル | Python | クラスを使ったキャラクターと特殊技の実装 |
| [ss2303](ss2303) | 顔検出アプリ | Python, OpenCV (YuNet), Tkinter | 顔検出、ぼかし、画像の差し替え、検出結果のCSV保存を行うGUIアプリ |
| [ss2304](ss2304) | CT画像処理 | Python | DICOMから3次元データ（MHD/RAW）を作成。二値化、モルフォロジー処理、連結成分のラベリングで体幹を抽出。[DICOM変換](ss2304/README_DICOM_2raw_mhd.md)・[体幹抽出](ss2304/README_CT_BodyCoreExtractor.md) |
| [ss2306](ss2306) | 画像フィルタリング | C++ | ウィンドウレベル調整、ソーベル、移動平均、メディアンフィルタ |
| [ss2307](ss2307) | 3次元画像の補間 | C++ | トリキュービック補間による医用画像の等方化 |
| [ss2308](ss2308) | 3次元画像の投影と高速化 | C++ | 回転を指定してCT画像のMIP（最大値投影）画像を生成する課題。MIP画像の生成には不具合が残っています |
| [ss2309](ss2309) | ArUcoマーカーによる距離計測 | C#, .NET, OpenCvSharp, Python | カメラキャリブレーションとピボット操作を行い、リアルタイムに距離を計測するWindowsアプリ |
| [RobotCar](RobotCar) | 自走ロボットカー | Python, PyTorch, OpenCV, ZeroMQ | カメラ画像の受信とキーボードでのモーター操作、画像処理、物体検出の試行、モデルのファインチューニング |

チームでのWebアプリ開発の課題は、別リポジトリの [WebGame](https://github.com/keishi85/WebGame) にあります。

### 注意
- 学習の記録として公開しています。開発当時の環境を前提としており、現在の動作は確認していません。
- データや学習済みモデルは含まれていないため、そのままでは実行できない課題があります。`RobotCar` には、学習に必要な一部のモジュールも含まれていません。
- 各フォルダのREADMEがある場合は、使い方をそちらに記載しています。

---

## English

> Category: skill seminar at my university lab

Code for assignments given in my lab, roughly one per week. Using C++, Python and C#, they cover topics from programming fundamentals to medical image processing, deep learning and application development.

### Assignments

| Folder | Topic | Languages and key tools | Description |
|---|---|---|---|
| [ss2301-01](ss2301-01) | Variadic minimum function | C++ | Finds the minimum of any number of arguments |
| [ss2301-02](ss2301-02) | English text capitalization | C++ | Capitalizes the first letter of words, with an optional file listing words to exclude |
| [ss2301-03](ss2301-03) | Text/binary detection | C++ | Determines whether a file is text or binary |
| [ss2302-01](ss2302-01) | Image cropping and padding | Python | Crops or pads grayscale images using one of five anchor points |
| [ss2302-02](ss2302-02) | RPG auto-battle | Python | Class-based characters with special moves |
| [ss2303](ss2303) | Face detection app | Python, OpenCV (YuNet), Tkinter | GUI app for face detection, blurring, image swapping and CSV export of results |
| [ss2304](ss2304) | CT image processing | Python | Builds 3D volumes (MHD/RAW) from DICOM files and extracts the trunk using thresholding, morphology and connected-component labeling. [DICOM conversion](ss2304/README_DICOM_2raw_mhd.md) · [Trunk extraction](ss2304/README_CT_BodyCoreExtractor.md) |
| [ss2306](ss2306) | Image filtering | C++ | Window/level adjustment and Sobel, moving average and median filters |
| [ss2307](ss2307) | 3D image interpolation | C++ | Makes medical image volumes isotropic using tricubic interpolation |
| [ss2308](ss2308) | 3D image projection and speed-up | C++ | Generates maximum intensity projections (MIPs) of CT volumes at specified rotations. A known bug affects MIP generation |
| [ss2309](ss2309) | Distance measurement with ArUco markers | C#, .NET, OpenCvSharp, Python | Windows app that measures distances in real time after camera calibration and a pivot procedure |
| [RobotCar](RobotCar) | Self-driving robot car | Python, PyTorch, OpenCV, ZeroMQ | Camera image reception and keyboard motor control, image processing, object detection experiments and model fine-tuning |

The team web app assignment is in a separate repository: [WebGame](https://github.com/keishi85/WebGame).

### Notes
- This repository is published as a record of my learning. The code assumes the original development environment, and I have not checked that it runs today.
- Data and trained models are not included, so some assignments cannot be run as they are. `RobotCar` also lacks some modules required for training.
- Where a folder has its own README, see it for usage instructions.
