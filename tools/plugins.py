"""Built-in plugin functions for OpenClaw server.

Each plugin is an async function with the signature:
    async def plugin_name(conn, arguments_str: str) -> ActionResponse

Plugins are registered via ``register_plugins(tool_manager)``.
"""

import json
import os
import difflib
from datetime import datetime
from pathlib import Path

from tools.tool_manager import Action, ActionResponse
from utils.logger import setup_logging

TAG = __name__
logger = setup_logging()

# ---------------------------------------------------------------------------
# Plugin: handle_exit_intent
# ---------------------------------------------------------------------------

async def handle_exit_intent(conn, arguments_str: str) -> ActionResponse:
    """End the conversation gracefully.

    Parses an optional ``say_goodbye`` argument; if absent, uses a default
    farewell.  Sets ``conn.close_after_reply = True`` so the connection layer
    knows to terminate after TTS playback.
    """
    try:
        say_goodbye = None
        if arguments_str and arguments_str.strip():
            try:
                args = json.loads(arguments_str)
                say_goodbye = args.get("say_goodbye")
            except (json.JSONDecodeError, AttributeError):
                pass

        if not say_goodbye:
            say_goodbye = "再见，祝您生活愉快！"

        conn.close_after_reply = True
        logger.bind(tag=TAG).info(f"退出意图已处理: {say_goodbye}")
        return ActionResponse(
            action=Action.RESPONSE,
            result="退出意图已处理",
            response=say_goodbye,
        )
    except Exception as e:
        logger.bind(tag=TAG).error(f"处理退出意图错误: {e}")
        return ActionResponse(
            action=Action.RESPONSE,
            result="退出意图处理失败",
            response="好的，再见！",
        )


# ---------------------------------------------------------------------------
# Plugin: play_music
# ---------------------------------------------------------------------------

# Module-level cache so the directory is scanned at most once per session
# (refreshed every ``refresh_time`` seconds, matching the reference behaviour).
import time as _time

_MUSIC_CACHE: dict = {}

_MUSIC_DIR_DEFAULT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "music",
)
_MUSIC_EXT_DEFAULT = (".mp3", ".wav", ".p3")
_MUSIC_REFRESH_DEFAULT = 60  # seconds


def _scan_music_dir(music_dir: str, music_ext: tuple) -> tuple[list, list]:
    """Return (relative_paths, stem_names) for all matching files under music_dir."""
    base = Path(music_dir)
    files: list[str] = []
    names: list[str] = []
    for f in base.rglob("*"):
        if f.is_file() and f.suffix.lower() in music_ext:
            rel = str(f.relative_to(base))
            files.append(rel)
            names.append(os.path.splitext(rel)[0])
    return files, names


def _init_music_cache(conn) -> dict:
    """Populate _MUSIC_CACHE from connection config (once per process)."""
    global _MUSIC_CACHE
    if _MUSIC_CACHE:
        return _MUSIC_CACHE

    config = getattr(conn, "config", {}) or {}
    plugins_config = config.get("plugins", {})

    if isinstance(plugins_config, dict) and "play_music" in plugins_config:
        mc = plugins_config["play_music"]
        music_dir = os.path.abspath(mc.get("music_dir", _MUSIC_DIR_DEFAULT))
        music_ext = tuple(mc.get("music_ext", _MUSIC_EXT_DEFAULT))
        refresh_time = mc.get("refresh_time", _MUSIC_REFRESH_DEFAULT)
    else:
        music_dir = _MUSIC_DIR_DEFAULT
        music_ext = _MUSIC_EXT_DEFAULT
        refresh_time = _MUSIC_REFRESH_DEFAULT

    files, names = _scan_music_dir(music_dir, music_ext) if os.path.isdir(music_dir) else ([], [])

    _MUSIC_CACHE.update({
        "music_dir": music_dir,
        "music_ext": music_ext,
        "refresh_time": refresh_time,
        "music_files": files,
        "music_file_names": names,
        "scan_time": _time.time(),
    })
    return _MUSIC_CACHE


def _maybe_refresh_files():
    """Re-scan the music directory if the cache has expired."""
    global _MUSIC_CACHE
    if not _MUSIC_CACHE:
        return
    if _time.time() - _MUSIC_CACHE["scan_time"] > _MUSIC_CACHE["refresh_time"]:
        music_dir = _MUSIC_CACHE["music_dir"]
        music_ext = _MUSIC_CACHE["music_ext"]
        if os.path.isdir(music_dir):
            files, names = _scan_music_dir(music_dir, music_ext)
            _MUSIC_CACHE["music_files"] = files
            _MUSIC_CACHE["music_file_names"] = names
        _MUSIC_CACHE["scan_time"] = _time.time()


def _find_best_match(song_name: str, music_files: list) -> str | None:
    """Return the file path with the highest SequenceMatcher ratio (>0.4)."""
    best_match = None
    highest_ratio = 0.0
    for music_file in music_files:
        stem = os.path.splitext(music_file)[0]
        ratio = difflib.SequenceMatcher(None, song_name, stem).ratio()
        if ratio > highest_ratio and ratio > 0.4:
            highest_ratio = ratio
            best_match = music_file
    return best_match


async def play_music(conn, arguments_str: str) -> ActionResponse:
    """Find and announce a music file from data/music/.

    Parses ``name`` (or ``song_name``) from arguments.  Uses fuzzy matching
    (SequenceMatcher ratio > 0.4) against the file stems.  If ``name`` is
    "random" or missing, picks the first available file (caller may randomise).

    Returns REQLLM with a short description so the LLM can compose a
    natural-language announcement; the actual audio playback is handled by
    higher-level layers that inspect the file path in the result.
    """
    try:
        song_name: str = "random"
        if arguments_str and arguments_str.strip():
            try:
                args = json.loads(arguments_str)
                song_name = args.get("name") or args.get("song_name") or "random"
            except (json.JSONDecodeError, AttributeError):
                pass

        cache = _init_music_cache(conn)
        _maybe_refresh_files()

        music_dir = cache["music_dir"]
        music_files = cache["music_files"]

        if not os.path.isdir(music_dir):
            logger.bind(tag=TAG).warning(f"音乐目录不存在: {music_dir}")
            return ActionResponse(
                Action.RESPONSE,
                result="音乐目录不存在",
                response="抱歉，我找不到音乐文件。",
            )

        if not music_files:
            logger.bind(tag=TAG).warning("音乐目录中没有音乐文件")
            return ActionResponse(
                Action.RESPONSE,
                result="没有音乐文件",
                response="抱歉，音乐库是空的。",
            )

        # Fuzzy-match or random selection
        if song_name and song_name.lower() != "random":
            matched = _find_best_match(song_name, music_files)
        else:
            matched = None

        if matched:
            music_path = os.path.join(music_dir, matched)
            display_name = os.path.splitext(matched)[0]
            logger.bind(tag=TAG).info(f"找到最匹配的歌曲: {matched}")
            result = json.dumps({
                "matched": True,
                "file": music_path,
                "name": display_name,
            }, ensure_ascii=False)
            return ActionResponse(
                action=Action.REQLLM,
                result=result,
                response="",
            )
        else:
            # Return the full list for the LLM / caller to pick from
            first = music_files[0]
            music_path = os.path.join(music_dir, first)
            display_name = os.path.splitext(first)[0]
            logger.bind(tag=TAG).info(f"随机播放: {first}")
            result = json.dumps({
                "matched": False,
                "file": music_path,
                "name": display_name,
                "all_files": [os.path.splitext(f)[0] for f in music_files],
            }, ensure_ascii=False)
            return ActionResponse(
                action=Action.REQLLM,
                result=result,
                response="",
            )

    except Exception as e:
        logger.bind(tag=TAG).error(f"播放音乐失败: {e}")
        return ActionResponse(
            action=Action.ERROR,
            result=str(e),
            response="播放音乐时出错了。",
        )


# ---------------------------------------------------------------------------
# Plugin: get_lunar
# ---------------------------------------------------------------------------

async def get_lunar(conn, arguments_str: str) -> ActionResponse:
    """Return the current lunar (农历) calendar date and related almanac data.

    Uses the ``cnlunar`` library (same as the reference ``get_time.py``).
    Falls back to a simple formatted string if cnlunar is not installed.

    Accepts optional arguments:
        date  (str, "YYYY-MM-DD") — query date; defaults to today
        query (str)               — what to include; defaults to basic info
    """
    try:
        date_str: str | None = None
        query: str | None = None

        if arguments_str and arguments_str.strip():
            try:
                args = json.loads(arguments_str)
                date_str = args.get("date")
                query = args.get("query")
            except (json.JSONDecodeError, AttributeError):
                pass

        if date_str:
            try:
                now = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                return ActionResponse(
                    action=Action.REQLLM,
                    result="日期格式错误，请使用YYYY-MM-DD格式，例如：2024-01-01",
                )
        else:
            now = datetime.now()

        if query is None:
            query = "默认查询干支年和农历日期"

        try:
            import cnlunar  # type: ignore
        except ImportError:
            # Graceful degradation: return a basic Gregorian-only response
            logger.bind(tag=TAG).warning("cnlunar 未安装，返回公历日期信息")
            result_text = (
                f"当前日期: {now.strftime('%Y年%m月%d日')}\n"
                "（农历详细信息需要安装 cnlunar 库）"
            )
            return ActionResponse(action=Action.REQLLM, result=result_text)

        lunar = cnlunar.Lunar(now, godType="8char")

        response_text = f"根据以下信息回应用户的查询请求，并提供与{query}相关的信息：\n"
        response_text += (
            "农历信息：\n"
            + "%s年%s%s\n" % (
                lunar.lunarYearCn,
                lunar.lunarMonthCn[:-1],
                lunar.lunarDayCn,
            )
            + "干支: %s年 %s月 %s日\n" % (
                lunar.year8Char, lunar.month8Char, lunar.day8Char
            )
            + "生肖: 属%s\n" % lunar.chineseYearZodiac
            + "八字: %s\n" % " ".join([
                lunar.year8Char, lunar.month8Char,
                lunar.day8Char, lunar.twohour8Char,
            ])
            + "今日节日: %s\n" % ",".join(filter(None, (
                lunar.get_legalHolidays(),
                lunar.get_otherHolidays(),
                lunar.get_otherLunarHolidays(),
            )))
            + "今日节气: %s\n" % lunar.todaySolarTerms
            + "下一节气: %s %s年%s月%s日\n" % (
                lunar.nextSolarTerm,
                lunar.nextSolarTermYear,
                lunar.nextSolarTermDate[0],
                lunar.nextSolarTermDate[1],
            )
            + "生肖冲煞: %s\n" % lunar.chineseZodiacClash
            + "星座: %s\n" % lunar.starZodiac
            + "宜: %s\n" % "、".join(lunar.goodThing[:10])
            + "忌: %s\n" % "、".join(lunar.badThing[:10])
            + "(默认返回干支年和农历日期；仅在要求查询宜忌信息时才返回本日宜忌)"
        )

        return ActionResponse(action=Action.REQLLM, result=response_text)

    except Exception as e:
        logger.bind(tag=TAG).error(f"获取农历信息失败: {e}")
        return ActionResponse(
            action=Action.ERROR,
            result=str(e),
            response="获取农历信息时出错了。",
        )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register_plugins(tool_manager):
    """Register all built-in plugins with the given ToolManager."""
    tool_manager.register_plugin(
        name="handle_exit_intent",
        description="当用户想结束对话或需要退出系统时调用",
        handler_func=handle_exit_intent,
        parameters={
            "type": "object",
            "properties": {
                "say_goodbye": {
                    "type": "string",
                    "description": "和用户友好结束对话的告别语",
                }
            },
            "required": ["say_goodbye"],
        },
    )

    tool_manager.register_plugin(
        name="play_music",
        description="唱歌、听歌、播放音乐的方法。",
        handler_func=play_music,
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "歌曲名称，如果用户没有指定具体歌名则为'random'。"
                        "示例: 用户:播放两只老虎 → 参数：两只老虎；"
                        "用户:播放音乐 → 参数：random"
                    ),
                }
            },
            "required": ["name"],
        },
    )

    tool_manager.register_plugin(
        name="get_lunar",
        description=(
            "用于具体日期的阴历/农历和黄历信息。"
            "用户可以指定查询内容，如：阴历日期、天干地支、节气、生肖、星座、八字、宜忌等。"
            "如果没有指定查询内容，则默认查询干支年和农历日期。"
        ),
        handler_func=get_lunar,
        parameters={
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "要查询的日期，格式为YYYY-MM-DD。如果不提供，则使用当前日期",
                },
                "query": {
                    "type": "string",
                    "description": "要查询的内容，例如阴历日期、天干地支、节日、节气、生肖、星座、八字、宜忌等",
                },
            },
            "required": [],
        },
    )
