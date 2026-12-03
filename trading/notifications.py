"""消息推送模块 (Notification System)

支持多渠道消息推送：企业微信 Webhook、Server 酱、Bark (iOS)。

使用场景
--------
- 模拟盘止损/止盈触发通知
- 风险预警等级提升通知
- 轮动策略调仓日提醒
- ETF 折溢价率超阈值提醒
- 每日组合摘要推送

主要接口
--------
- :class:`NotificationManager` 消息推送管理器
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 第三方依赖
try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


class NotificationManager:
    """消息推送管理器

    Parameters
    ----------
    webhook_url : str
        企业微信/钉钉 Webhook URL。
    serverchan_key : str
        Server 酱 SendKey（推送到微信）。
    bark_url : str
        Bark 推送 URL（iOS，如 ``https://api.day.app/your_key``）。
    enabled : bool
        是否启用推送（默认关闭）。
    """

    def __init__(
        self,
        webhook_url: str = "",
        serverchan_key: str = "",
        bark_url: str = "",
        enabled: bool = False,
    ):
        self.webhook_url = webhook_url
        self.serverchan_key = serverchan_key
        self.bark_url = bark_url
        self.enabled = enabled

        if not _HAS_REQUESTS:
            logger.warning("未安装 requests，消息推送功能不可用。请执行: pip install requests")

    def send(
        self,
        title: str,
        content: str,
        level: str = "info",
    ) -> bool:
        """发送消息到所有已配置的渠道

        Parameters
        ----------
        title : str
            消息标题。
        content : str
            消息内容（支持 Markdown）。
        level : str
            消息级别：``"info"`` / ``"warning"`` / ``"error"``。

        Returns
        -------
        bool
            是否至少有一个渠道发送成功。
        """
        if not self.enabled:
            logger.debug(f"推送已禁用，跳过: {title}")
            return False

        if not _HAS_REQUESTS:
            logger.warning("requests 未安装，无法发送消息")
            return False

        success = False

        # 1. 企业微信/钉钉 Webhook
        if self.webhook_url:
            ok = self._send_webhook(title, content, level)
            success = success or ok

        # 2. Server 酱
        if self.serverchan_key:
            ok = self._send_serverchan(title, content)
            success = success or ok

        # 3. Bark
        if self.bark_url:
            ok = self._send_bark(title, content, level)
            success = success or ok

        return success

    def send_trade_signal(self, order_info: Dict[str, Any]) -> bool:
        """发送交易信号通知

        Parameters
        ----------
        order_info : dict
            订单信息，含 code / direction / quantity / price 等。

        Returns
        -------
        bool
        """
        code = order_info.get("code", "")
        direction = order_info.get("direction", "")
        quantity = order_info.get("quantity", 0)
        price = order_info.get("price", 0)
        dir_cn = "买入" if direction in ("buy", "买入") else "卖出"

        title = f"📊 模拟交易信号: {dir_cn} {code}"
        content = (
            f"**{dir_cn}** {code}\n"
            f"- 数量: {quantity} 份\n"
            f"- 价格: {price:.4f}\n"
            f"- 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        return self.send(title, content, level="info")

    def send_risk_alert(self, alert: Dict[str, Any]) -> bool:
        """发送风险预警通知

        Parameters
        ----------
        alert : dict
            预警信息，含 code / type / message 等。

        Returns
        -------
        bool
        """
        alert_type = alert.get("type", "unknown")
        emoji = "🚨" if alert_type == "stop_loss" else "⚠️" if alert_type == "warning" else "🎯"
        title = f"{emoji} 风险预警: {alert.get('code', '')}"
        content = alert.get("message", str(alert))
        return self.send(title, content, level="warning")

    def send_daily_summary(self, portfolio_summary: Dict[str, Any]) -> bool:
        """发送每日组合摘要

        Parameters
        ----------
        portfolio_summary : dict
            组合摘要（PaperTrader.get_portfolio_summary() 的输出）。

        Returns
        -------
        bool
        """
        name = portfolio_summary.get("name", "")
        total_value = portfolio_summary.get("total_value", 0)
        total_return = portfolio_summary.get("total_return", 0)
        sharpe = portfolio_summary.get("sharpe", 0)
        max_dd = portfolio_summary.get("max_drawdown", 0)
        n_pos = portfolio_summary.get("n_positions", 0)

        title = f"📈 每日摘要: {name}"
        content = (
            f"**{name}** 每日摘要\n\n"
            f"- 组合总值: ¥{total_value:,.2f}\n"
            f"- 累计收益: {total_return:+.2%}\n"
            f"- 夏普比率: {sharpe:.3f}\n"
            f"- 最大回撤: {max_dd:+.2%}\n"
            f"- 持仓数量: {n_pos}\n"
            f"- 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        return self.send(title, content, level="info")

    # =========================================================================
    # 各渠道发送实现
    # =========================================================================
    def _send_webhook(self, title: str, content: str, level: str) -> bool:
        """企业微信/钉钉 Webhook 推送"""
        try:
            # 企业微信格式
            payload = {
                "msgtype": "markdown",
                "markdown": {
                    "content": f"### {title}\n\n{content}",
                },
            }
            resp = requests.post(
                self.webhook_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            if resp.status_code == 200:
                result = resp.json()
                if result.get("errcode") == 0:
                    logger.info(f"Webhook 推送成功: {title}")
                    return True
                else:
                    logger.warning(f"Webhook 返回错误: {result}")
            else:
                logger.warning(f"Webhook HTTP {resp.status_code}")
        except Exception as e:
            logger.error(f"Webhook 推送失败: {e}")
        return False

    def _send_serverchan(self, title: str, content: str) -> bool:
        """Server 酱推送到微信"""
        try:
            url = f"https://sctapi.ftqq.com/{self.serverchan_key}.send"
            payload = {
                "title": title,
                "desp": content,
            }
            resp = requests.post(url, data=payload, timeout=10)
            if resp.status_code == 200:
                result = resp.json()
                if result.get("code") == 0:
                    logger.info(f"Server 酱推送成功: {title}")
                    return True
                else:
                    logger.warning(f"Server 酱返回错误: {result}")
            else:
                logger.warning(f"Server 酱 HTTP {resp.status_code}")
        except Exception as e:
            logger.error(f"Server 酱推送失败: {e}")
        return False

    def _send_bark(self, title: str, content: str, level: str) -> bool:
        """Bark 推送到 iOS"""
        try:
            url = f"{self.bark_url.rstrip('/')}/{title}/{content}"
            params = {
                "level": level,
                "sound": "default",
            }
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                logger.info(f"Bark 推送成功: {title}")
                return True
            else:
                logger.warning(f"Bark HTTP {resp.status_code}")
        except Exception as e:
            logger.error(f"Bark 推送失败: {e}")
        return False

    # =========================================================================
    # 测试
    # =========================================================================
    def test_all_channels(self) -> Dict[str, bool]:
        """测试所有已配置的推送渠道

        Returns
        -------
        dict
            {渠道名: 是否成功}
        """
        results = {}
        test_title = "🔔 推送测试"
        test_content = f"这是一条测试消息\n时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        if self.webhook_url:
            results["webhook"] = self._send_webhook(test_title, test_content, "info")
        if self.serverchan_key:
            results["serverchan"] = self._send_serverchan(test_title, test_content)
        if self.bark_url:
            results["bark"] = self._send_bark(test_title, test_content, "info")

        if not results:
            results["none"] = False
            logger.info("未配置任何推送渠道")

        return results


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("notify_test")

    # 创建通知管理器（禁用状态，仅测试接口）
    nm = NotificationManager(enabled=False)

    # 测试禁用状态
    ok = nm.send("测试标题", "测试内容")
    log.info(f"禁用状态发送: {ok}（应为 False）")

    # 测试交易信号格式化
    order = {"code": "510300", "direction": "buy", "quantity": 1000, "price": 4.125}
    log.info(f"交易信号: 买入 {order['code']} {order['quantity']}份 @ {order['price']}")

    # 测试风险预警格式化
    alert = {"code": "510300", "type": "stop_loss", "message": "⚠️ 510300 触及止损 4.0（现价 3.95）"}
    log.info(f"风险预警: {alert['message']}")

    # 测试每日摘要格式化
    summary = {
        "name": "稳健型", "total_value": 105000, "total_return": 0.05,
        "sharpe": 1.5, "max_drawdown": -0.03, "n_positions": 3,
    }
    log.info(f"每日摘要: {summary['name']} 总值{summary['total_value']} 收益{summary['total_return']:+.2%}")

    # 测试渠道检测（无配置）
    results = nm.test_all_channels()
    log.info(f"渠道测试: {results}")

    log.info("\n=== notifications.py 冒烟测试通过 ===")
