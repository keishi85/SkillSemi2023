# スキルゼミ課題 SS2301-03

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名：テキスト・バイナリ識別

氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1
- Clang 14.0.3

## 実行方法

- % g++ -std=c++14 ss2301-03.cpp
- % ./a.out

## コメント

- `t.txt` と `img.png` の先頭バイトを使ってテキストとバイナリを判定します。バイナリの例を試すには `img.png` を用意してください。

## English

### Text and binary file detection

The demo classifies `t.txt` and `img.png` using the first byte of each nonempty file. Supply your own `img.png` to run the binary-file example.

Originally developed on macOS Ventura 13.3.1 with Clang 14.0.3.

```sh
g++ -std=c++14 ss2301-03.cpp
./a.out
```
