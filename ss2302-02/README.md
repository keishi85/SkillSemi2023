# スキルゼミ課題 SS2302-02

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名： RPGゲームの簡易自動バトル

氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1
- python 3.9.12

## 実行方法

- % python3 DragonQuestGame.py

## コメント

### 使い方
class Characterのインスタンスを作成し，start_battleメソッドを呼び出すことで自動的に
スライム、ミイラ、ドラゴンの中からランダムに1〜4体が出現し、戦いが始まります。

start_battle_Demon_Kingメソッドの呼び出すことで，魔王との戦いが始まる．




### 特徴
攻撃のターンでは特殊メソッドが使える場合，1/3の確率で使う．(魔王は1/4の確率)
また，攻撃対象は一番HPが低い相手を選ぶ．

### 特殊メソッドに関して
勇者: 「回復」一番HPが少ない味方を15だけ回復させる
魔法使い: 「氷の魔法」相手に40のダメージを与える
ドラゴン: 「炎を吐く」相手に25のダメージを与える
魔王: 「雷」相手全体に20のダメージ

作成者の表記は [`characters.py` のヘッダー](characters.py) にあります。

## English

### RPG auto-battle

Originally developed on macOS Ventura 13.3.1 with Python 3.9.12.

```sh
python3 DragonQuestGame.py
```

The `start_battle` method starts a battle against one to four randomly selected slimes, mummies or dragons. The `start_battle_Demon_King` method starts the Demon King battle. Attacks target the opponent with the lowest HP. When a special move is available, characters normally use it with a one-in-three chance. The Demon King uses his special move with a one-in-four chance.

| Character | Special move |
|---|---|
| Hero | Restores 15 HP to the ally with the lowest HP |
| Mage | Deals 40 damage with an ice spell |
| Dragon | Deals 25 damage with fire breath |
| Demon King | Deals 20 lightning damage to each opponent |

The original author attribution is recorded in [the `characters.py` header](characters.py).
