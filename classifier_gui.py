import sys
from pathlib import Path

from PySide6.QtWidgets import (QMainWindow, QWidget, QComboBox, QLabel, 
QPushButton, QFormLayout, QHBoxLayout, QVBoxLayout, QApplication)

from live_classifier import LiveClassifier
from video_classifier import VideoClassifier


class ClassifierGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pose Classifier")
        self.script_dir = Path(__file__).resolve().parent

        self.model_paths = {
            "kNN": self.script_dir / "trained_models/knn.joblib",
            "SVM (RBF)": self.script_dir / "trained_models/svm_rbf.joblib",
            "SVM (Linear)": self.script_dir / "trained_models/svm_linear.joblib",
            "Logistic Regression": self.script_dir / "trained_models/log_reg.joblib",
            "Random Forest": self.script_dir / "trained_models/random_forest.joblib",
        }

        self.model_combobox = QComboBox()
        self.model_combobox.addItems(list(self.model_paths.keys()))

        live_button = QPushButton("Run Live Classifier")
        live_button.clicked.connect(self.run_live)

        video_button = QPushButton("Run Video Classifier")
        video_button.clicked.connect(self.run_video)

        self.status_label = QLabel("")
        self.path_label = QLabel(str(self.current_model_path()))
        self.model_combobox.currentIndexChanged.connect(self.update_path_label)

        container = QWidget()
        form = QFormLayout()


        form.addRow("Model", self.model_combobox)
        form.addRow("Path", self.path_label)

        button_row = QHBoxLayout()
        button_row.addWidget(live_button)
        button_row.addWidget(video_button)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addLayout(button_row)
        layout.addWidget(self.status_label)

        container.setLayout(layout)
        self.setCentralWidget(container)

    def current_model_path(self):
        name = self.model_combobox.currentText()
        return self.model_paths.get(name)

    def update_path_label(self):
        self.path_label.setText(str(self.current_model_path()))

    def run_live(self):
        self.start_run("live")

    def run_video(self):
        self.start_run("video")

    def start_run(self, mode: str):
        model_path = self.current_model_path()
        if not model_path.exists():
            self.status_label.setText(f"Model not found: {model_path}")
            return

        self.status_label.setText("Running, press 'q' in the running classifier window to end.")
        QApplication.processEvents()

        if mode == "live":
            LiveClassifier(str(model_path))
        else:
            VideoClassifier(str(model_path))

        self.status_label.setText("Finished!")


def main():
    app = QApplication(sys.argv)
    window = ClassifierGUI()
    window.resize(640, 150)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
