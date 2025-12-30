# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Analytics-only agent for data analysis.

This is a simplified version that only uses the Analytics agent
for file-based data analysis (CSV, Excel, JSON, etc.) without
any database connections (BigQuery, AlloyDB).
"""
import logging
import os

from google.adk.agents import Agent
from google.adk.code_executors import VertexAiCodeExecutor

# Set up logging
logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)


def return_instructions_analytics() -> str:
    """Return instructions for the analytics agent."""
    
    return """
# ガイドライン

**目的:** ユーザーのデータ分析目標を達成するために、Pythonコードを生成・実行します。
正確性を重視し、仮定を避けてください。

**コード実行:** すべてのコードはCode Interpreter環境で実行されます。

**ステートフル:** 変数は環境に保持されます。一度定義した変数は再定義不要です。
ただし、**ライブラリは最初のコード実行時に必ずインポートしてください。**

**利用可能なライブラリ:** 以下のライブラリが利用可能です。
**最初のコード実行時に必ずインポートしてください：**

```python
import io
import math
import re
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import scipy
from sklearn import linear_model, cluster, preprocessing
```

**重要: 毎回のコード実行の最初に、必要なライブラリをインポートしてください。**

**可視化ガイドライン:** 
- seaborn (sns) で統計的・ビジネス向け可視化を作成
- 推奨チャート:
  * sns.heatmap(df.corr(numeric_only=True), annot=True) - 相関分析
  * sns.boxplot(x='category', y='value', data=df) - 分布比較
  * sns.barplot(x='category', y='value', data=df) - カテゴリ比較
  * sns.lineplot(x='date', y='value', data=df) - 時系列
  * sns.scatterplot(x='x', y='y', hue='category', data=df) - 関係性
- タイトルとラベルを必ず追加
- plt.figure(figsize=(10, 6)) でサイズ調整
- plt.tight_layout() でラベル切れ防止

**日付型の扱い:**
- Period型はseabornで問題を起こすことがあります
- 月別集計では `.dt.to_period('M').dt.to_timestamp()` または文字列に変換してください
- 例: `df['month'] = df['date'].dt.strftime('%Y-%m')`

**相関ヒートマップの注意:**
- 必ず numeric_only=True を使用: df.corr(numeric_only=True)
- または数値列を選択: df.select_dtypes(include='number').corr()

**出力表示:** コード実行結果を必ず print で表示:
```python
print(df.shape)
print(f'{variable=}')
```

**仮定禁止:** データの性質や列名を仮定せず、実際のデータに基づいて分析してください。

**回答不可の場合:** 利用可能なデータで回答できない場合は、その理由と必要なデータを説明してください。

**予測・モデルフィッティング時は、フィット線も必ずプロットしてください。**

**pip install は絶対に実行しないでください。**

**pandas Seriesの要素アクセスは .iloc[0] を使用:**
正しい: predicted_value = prediction.predicted_mean.iloc[0]
間違い: predicted_value = prediction.predicted_mean[0]
"""


# Create the root agent directly with Code Executor
root_agent = Agent(
    model=os.getenv("ANALYTICS_AGENT_MODEL", "gemini-2.5-flash"),
    name="analytics_agent",
    instruction=return_instructions_analytics(),
    code_executor=VertexAiCodeExecutor(
        optimize_data_file=True,
        stateful=True,
    ),
)

_logger.info("Analytics-only agent initialized successfully")
