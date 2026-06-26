"""A 股择股评分系统 (ashare_screener).

自上而下 4 层漏斗 + 风控的可执行实现:
  market      第0层  市场环境闸门
  fundamental 第2层  公司基本面 + 订单(合同负债)
  valuation   第3层  估值分位
  timing      第4层  技术 / 资金面择时
  filters     一票否决(ST/质押/商誉/解禁...)
  scoring     聚合打分 -> 0~100
"""

__version__ = "0.1.0"
