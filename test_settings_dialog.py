import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

from app import SettingsDialog


class SettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_settings_scroll_and_save_controls_remain_accessible(self):
        dialog = SettingsDialog(
            "Assistant instructions",
            "en-US-GuyNeural",
            "high",
            15,
            "short",
            None,
            "",
            False,
            "off",
        )

        self.assertTrue(dialog.scroll_area.widgetResizable())
        self.assertIs(dialog.buttons.parent(), dialog)
        self.assertEqual(dialog.voice_sensitivity.currentData(), "high")
        self.assertEqual(
            dialog.voice_sensitivity.itemData(
                dialog.voice_sensitivity.findText("Normal")
            ),
            "normal",
        )

        dialog.buttons.button(QDialogButtonBox.StandardButton.Save).click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)


if __name__ == "__main__":
    unittest.main()
