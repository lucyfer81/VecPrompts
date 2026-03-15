#!/usr/bin/env python3
"""VecPrompts - 提示词 RAG 交互式 CLI"""
from prompt_toolkit import prompt
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from config import config
from rag import retrieve
from generator import generator


def print_header():
    """打印欢迎信息"""
    print("\n" + "━" * 50)
    print("VecPrompts - 提示词 RAG 助手")
    print("━" * 50)
    print("输入您的需求，我将帮您生成提示词")
    print("输入 :q 退出，:h 查看帮助")
    print("━" * 50 + "\n")


def print_help():
    """打印帮助信息"""
    print("\n【帮助】")
    print("  直接输入需求描述，我会检索相关提示词并生成新的")
    print("  :q  - 退出程序")
    print("  :h  - 显示帮助")
    print("  :k N - 设置返回结果数量（默认 5）")
    print()


def process_query(user_input: str, top_k: int) -> None:
    """处理用户查询"""
    # 1. 检索
    print("\n正在检索相关提示词...")
    results = retrieve(user_input, top_k=top_k)
    print(f"   找到 {len(results)} 条相关参考")

    # 显示检索来源
    for idx, r in enumerate(results, 1):
        title = r.get('title', 'unknown')
        if title and len(title) > 30:
            title = title[:30] + "..."
        print(f"   [{idx}] [{r['source']}] {title} (距离: {r['distance']:.4f})")

    # 2. 生成
    print("\n正在生成提示词...")
    generated = generator.generate(user_input, results)

    # 3. 输出结果
    print("\n" + "━" * 50)
    print("【生成的提示词】")
    print("━" * 50)
    print(generated)
    print("━" * 50 + "\n")


def main():
    """主循环"""
    config.validate()
    print_header()

    top_k = config.TOP_K
    history = FileHistory(".prompt_history")

    while True:
        try:
            user_input = prompt(
                "请输入需求> ",
                history=history,
                auto_suggest=AutoSuggestFromHistory(),
                multiline=False,
            ).strip()

            if not user_input:
                continue

            # 命令处理
            if user_input == ":q":
                print("再见！\n")
                break
            elif user_input == ":h":
                print_help()
            elif user_input.startswith(":k "):
                try:
                    top_k = int(user_input[3:])
                    print(f"已设置返回数量: {top_k}\n")
                except ValueError:
                    print("无效数字\n")
            else:
                process_query(user_input, top_k)

        except KeyboardInterrupt:
            print("\n\n再见！\n")
            break
        except Exception as e:
            print(f"\n错误: {e}\n")


if __name__ == "__main__":
    main()
