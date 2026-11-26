"""Run the NEXORA Assistant chatbot:  python chat.py [--lang ar] [--rtl-fix]"""
import sys

from core.chatbot.cli import run_chat

if __name__ == "__main__":
    sys.exit(run_chat())
