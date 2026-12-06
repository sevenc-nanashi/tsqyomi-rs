# tsqyomi-rs

[tsqyomi](https://github.com/tsukumijima/pyopenjtalk-plus/tree/674ba8fb7e27e9eca0ef649ff59f2394bb691ce5/pyopenjtalk/tsqyomi)（Text-to-Speech Quick Yomi Optimized Minimal Inferencer）の Rust 移植。

> [!WARNING]
> tsqyomi-rsは非公式移植です。
> 元の tsqyomi は Python で書かれており、推論には ONNX Runtime を使っていますが、この移植版では、さまざまなプラットフォームでビルド・実行しやすくするため、Rust 製の推論ライブラリ tract を使います。

## ワークスペースの構成

- `crates/tsqyomi`: 文脈に応じて読みを推定するコアライブラリ。
  - 現在、tsqyomiの機械学習モデルを動かすだけの部分を移植しています。周囲の品詞からのルールベースの処理はcrates/tsqyomi内には含まれていません。
- `crates/jpreprocess-tsqyomi`: tsqyomi のモデルを使う [jpreprocess](https://github.com/jpreprocess/jpreprocess) 用のトークナイザー。

## 謝辞

このプロジェクトは [tsqyomi](https://github.com/tsukumijima/pyopenjtalk-plus/tree/674ba8fb7e27e9eca0ef649ff59f2394bb691ce5/pyopenjtalk/tsqyomi) をもとにしており、[tsqyomi-model](https://huggingface.co/Aivis-Project/tsqyomi-models) で公開されているモデルを使用しています。

<details>
<summary>pyopenjtalk-plus のライセンス</summary>

```
MIT License

Copyright (c) 2024-2026 Aivis Project

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

```
MIT License

Copyright (c) 2018: Ryuichi Yamamoto.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

</details>
<details>
<summary>tsqyomi-model のライセンス</summary>

```
MIT License

Copyright (c) 2026 Aivis Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
