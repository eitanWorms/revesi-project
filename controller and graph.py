import sys
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QGridLayout,
    QPushButton, QVBoxLayout, QLabel, QMessageBox
)
from PyQt6.QtCore import pyqtSlot as Slot, QTimer

from game import Game


# ==============================================================================
# 1. THE VIEW
# ==============================================================================
class ReversiView(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eitan's Reversi - Agent (X) vs Manual (O)")
        self.setFixedSize(400, 480)

        self.general_layout = QVBoxLayout()
        self._central_widget = QWidget(self)
        self.setCentralWidget(self._central_widget)
        self._central_widget.setLayout(self.general_layout)

        self.status_label = QLabel("Initializing...")
        self.status_label.setStyleSheet(
            "font-size: 16px; font-weight: bold; margin-bottom: 10px; color: #333;"
        )
        self.general_layout.addWidget(self.status_label)

        self.buttons = {}
        self.board_layout = QGridLayout()
        self.general_layout.addLayout(self.board_layout)
        self._create_board_grid()

    def _create_board_grid(self):
        for row in range(8):
            for col in range(8):
                btn = QPushButton("")
                btn.setFixedSize(50, 50)
                btn.setStyleSheet("""
                    QPushButton {
                        font-size: 28px;
                        font-weight: bold;
                        text-align: center;
                    }
                """)
                self.buttons[(row, col)] = btn
                self.board_layout.addWidget(btn, row, col)

    def update_button(self, row, col, player_mark):
        btn = self.buttons[(row, col)]
        btn.setEnabled(False)

        if player_mark == 1:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: black;
                    border-radius: 20px;
                    border: 1px solid #333;
                }
            """)
        elif player_mark == 2:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: blue;
                    border-radius: 20px;
                    border: 1px solid #333;
                }
            """)

    def reset_view(self):
        for btn in self.buttons.values():
            btn.setText("")
            btn.setEnabled(True)
            btn.setStyleSheet("font-size: 28px; font-weight: bold;")
        self.status_label.setText("New Game Started")

    def show_message(self, message):
        QMessageBox.information(self, "Game Info", message)


# ==============================================================================
# 2. THE CONTROLLER
# ==============================================================================
class Reversi_controller:
    def __init__(self, model, view):
        self._model = model
        self._view = view
        self._connect_signals()
        self.start_new_game()

    def _connect_signals(self):
        for (row, col), btn in self._view.buttons.items():
            btn.clicked.connect(lambda _, r=row, c=col: self._handle_human_move(r, c))

    def start_new_game(self):
        self._model.reset_table()
        self._view.reset_view()
        self._view.status_label.setText("Agent (X) is thinking...")
        QTimer.singleShot(500, self._handle_ai_move)

    @Slot()
    def _handle_human_move(self, row, col):
        if not self._model.make_human_move(row, col):
            if not self._human_has_legal_moves():
                # decide winner by piece count directly
                if self._model.agent_pieces > self._model.rival_pieces:
                    result = "agent win"
                elif self._model.rival_pieces > self._model.agent_pieces:
                    result = "rival win"
                else:
                    result = "tie"
                self._view.status_label.setText(f"Game Over: {result}")
                self._view.show_message(f"No legal moves left for you! Result: {result}")
                self.start_new_game()
            return

        self._view.update_button(row, col, 2)
        self._sync_board_view()
        if self._check_game_over():
            return

        agent_has_moves = any(
            self._model.check_move_legal(move, 1)[0]
            for move in self._model.empty_indexes
        )
        if not agent_has_moves:
            if self._model.agent_pieces > self._model.rival_pieces:
                result = "agent win"
            elif self._model.rival_pieces > self._model.agent_pieces:
                result = "rival win"
            else:
                result = "tie"
            self._view.status_label.setText(f"Game Over: {result}")
            self._view.show_message(f"Agent has no legal moves! Result: {result}")
            self.start_new_game()
            return





        self._view.status_label.setText("Agent (X) is thinking...")
        self._view.centralWidget().setEnabled(False)
        QTimer.singleShot(500, self._handle_ai_move)

    def _handle_ai_move(self):
        self._model.perform_heuristic_agent_move()

        # sync immediately so AI flipped pieces show right away
        self._sync_board_view()

        if self._check_game_over():
            self._view.centralWidget().setEnabled(True)
            return

        # check if human has any legal moves left
        if not self._human_has_legal_moves():
            if self._model.agent_pieces > self._model.rival_pieces:
                result = "agent win"
            elif self._model.rival_pieces > self._model.agent_pieces:
                result = "rival win"
            else:
                result = "tie"
            self._view.status_label.setText(f"Game Over: {result}")
            self._view.show_message(f"No legal moves left for you! Result: {result}")
            self.start_new_game()
            return

        self._view.centralWidget().setEnabled(True)
        self._view.status_label.setText("Your Turn (O)")



    def _human_has_legal_moves(self):
        for move in self._model.empty_indexes:
            is_legal, _ = self._model.check_move_legal(move, 2)
            if is_legal:
                return True
        return False

    def _sync_board_view(self):
        for r in range(8):
            for c in range(8):
                val = self._model.get_cell_state(r, c)
                if val != 0:
                    self._view.update_button(r, c, val)

    def _check_game_over(self):
        outcome = self._model.get_game_state()
        if outcome != 'ongoing':
            self._view.status_label.setText(f"Game Over: {outcome}")
            self._view.show_message(f"Result: {outcome}")
            self.start_new_game()
            return True
        return False


# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)

    game_model = Game()
    game_view = ReversiView()
    game_view.show()

    controller = Reversi_controller(model=game_model, view=game_view)

    sys.exit(app.exec())
