import io
import unittest
from contextlib import redirect_stdout

from subber.ui import TerminalUI


class TerminalUITest(unittest.TestCase):
    def test_plain_output_strips_rich_markup_with_style_arguments(self) -> None:
        ui = TerminalUI(version="test", enabled=False)
        buf = io.StringIO()

        with redirect_stdout(buf):
            ui.print("[bold blue][1] 队列[/bold blue]")

        self.assertEqual(buf.getvalue().strip(), "[1] 队列")


if __name__ == "__main__":
    unittest.main()
