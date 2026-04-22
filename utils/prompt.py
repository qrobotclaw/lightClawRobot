"""
系统提示词构建器 - 简化版本
用于将配置提示词注入时间上下文
"""

from datetime import datetime


def build_system_prompt(config: dict) -> str:
    """构建系统提示词，包含上下文注入。

    从config中获取提示词，用<identity>标签包装，
    并附加当前时间上下文。

    Args:
        config: 配置字典，需包含 'prompt' 键

    Returns:
        str: 格式化后的系统提示词
    """
    base_prompt = config.get("prompt", "你是一个语音助手。")

    now = datetime.now()
    time_str = now.strftime("%H:%M")
    date_str = now.strftime("%Y-%m-%d")
    weekday_names = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekday_names[now.weekday()]

    prompt = f"<identity>\n{base_prompt}\n</identity>\n\n"
    prompt += f"<context>\n"
    prompt += f"- 当前时间：{time_str}\n"
    prompt += f"- 今天日期：{date_str} ({weekday})\n"
    prompt += f"</context>"

    return prompt
