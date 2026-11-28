# スキルゼミ課題 SS2303

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名：顔画像検出アプリケーション

氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1
- python 3.9.12

## 実行方法

```sh
python3 src/main.py
```

顔検出には [検出モジュール](src/moduls/controllers/detect_face_img.py) と同じフォルダに `face_detection_yunet_2023mar.onnx` が必要です。


### 使い方

    ss2303/src/main.py

上記を実行するとアプリケーションが実行されます．
1. "Select" を押して画像ファイルを選択
2. "Show" : 画像を表示
3. "Detect" : 画像から顔領域の検出. その際に顔画像は右の場所に保存される
`ss2303/image/face_img`
4. "Process" : 'Blur', 'Swap'の加工処理を選択可能
- 'Blur' : 顔領域にモザイクを入れる. 選択されるとスライダーが表示され，調整可能．"Reset"を押すことでスライダーは消える．
- 'Swap' : 選択した画像と顔領域の部分を取り替える
5. "Reset" : 入力した時の画像に戻す．スライダーが表示されている場合，消す
6. "Save" : 顔領域を検出し，それを描画した画像とデータ*（csv）を右の場所に保存
    `ss2303/image/saved_data`

#### データ*(csv)
X座標, Y座標, 幅, 高さ, 右目X座標, 右目Y座標, 左目X座標,
左目Y座標, 鼻X座標, 鼻Y座標, 右口角X座標, 右口角Y座標,
左口角X座標, 左口角Y座標, 信頼度

## 工夫した点
- ぼかし度合いをスライダーで調整可能にした
- 押したらエラーが出るボタンは押せないように実装した

## English

### Face detection app

This Tkinter app uses OpenCV's YuNet face detector. The original environment was macOS Ventura 13.3.1 with Python 3.9.12. Face detection requires `face_detection_yunet_2023mar.onnx` alongside the [detector module](src/moduls/controllers/detect_face_img.py).

```sh
python3 src/main.py
```

1. Click **Select** to choose an image and **Show** to display it.
2. Click **Detect** to locate faces. Cropped faces are saved under `image/face_img/`.
3. Under **Process**, choose **Blur** to pixelate faces with an adjustable slider, or **Swap** to replace face regions with a selected image.
4. Click **Reset** to restore the original image and hide the slider.
5. Click **Save** to export the annotated image and a CSV file under `image/saved_data/`.

The CSV records the bounding box (x, y, width and height), the x/y coordinates of both eyes, the nose and both corners of the mouth, and the detection confidence. Buttons are disabled when their actions are unavailable.
