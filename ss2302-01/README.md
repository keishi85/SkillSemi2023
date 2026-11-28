# スキルゼミ課題 SS2302-01

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名： グレースケール画像のcropping / padding

氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1

## 実行方法

```sh
mkdir -p saved_img
python3 image_resizer.py input.png output.png 256 256 0
```

出力ファイル名の後で幅、高さ、基点を順に指定します。画像は `saved_img/` に保存されます。

## コメント

### 使い方

クラスImageProcessのインスタンスでは引数に
- 入力画像ファイル名
- 出力画像ファイル名
を取得する

メソッド `resizer()`の引数では
- 出力画像サイズ
- cropping / padding の基点(0-4)を指定(デフォルトは0)
- 0: 中央
- 1: 左上
- 2: 左下
- 3: 右下
- 4: 右上

### 特徴

paddingでは黒い背景を追加する．

## English

### Cropping and padding grayscale images

The script uses Pillow and NumPy and was developed on macOS Ventura 13.3.1. It converts the input to grayscale, crops the image or pads it with black pixels, and saves the result under `saved_img/`.

```sh
mkdir -p saved_img
python3 image_resizer.py input.png output.png 256 256 0
```

The arguments after the output filename are width, height and anchor. The anchors are `0` for center, `1` for top left, `2` for bottom left, `3` for bottom right and `4` for top right. When calling `ImageProcess.resizer` from Python, pass the size as a `(width, height)` tuple. The anchor defaults to `0` in the method.
