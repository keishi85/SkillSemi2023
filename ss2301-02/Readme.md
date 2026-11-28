# スキルゼミ課題 SS2301-02

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名：英文キャピタライズ
氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1
- Clang 14.0.3

## 実行方法

- % g++ -std=c++14 ss2301-02.cpp
- % ./a.out

## コメント

- class TextAnalysisのインストラクタの引数に，テキスト解析を行う文字列を指定する．（textに格納）
- capitalize関数は, textの英単語の先頭文字を大文字に変換する．デフォルト（引数に何も指定しない）では，主な前置詞，等位接続詞，冠詞は大文字にしない．
- 引数にファイル名を指定した場合，そのファイルに含まれる英単語（カンマ区切り）は大文字にしない．
- get関数: textを取得
- clear関数: 大文字にしない英単語をリセットする

## English

### English text capitalization

`TextAnalysis` takes the input text in its constructor. The `capitalize` method capitalizes the first letter of each eligible word. By default, it leaves common prepositions, coordinating conjunctions and articles unchanged. Pass the path to a comma-separated word list to supply exclusions. Use `get` to retrieve the text and `clear` to reset the exclusion list.

Originally developed on macOS Ventura 13.3.1 with Clang 14.0.3.

```sh
g++ -std=c++14 ss2301-02.cpp
./a.out
```
