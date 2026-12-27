from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from pytorch_tabnet.tab_model import TabNetClassifier


class MLPModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ModelService:
    REQUIRED = [
        "mlp_model.pth", "tabnet_model.zip", "mlp_preprocessor.joblib",
        "tabnet_preprocessor.joblib", "label_encoder.joblib", "metadata.json", "mlp_config.json"
    ]

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.device = torch.device("cpu")
        self.ready = all((self.model_dir / name).exists() for name in self.REQUIRED)
        self.error = None
        self.mlp = self.tabnet = None
        self.preprocessor_mlp = self.preprocessor_tabnet = self.label_encoder = None
        self.metadata = self.mlp_config = {}
        if self.ready:
            try:
                self._load()
            except Exception as exc:
                self.ready = False
                self.error = str(exc)

    def _load(self):
        with open(self.model_dir / "metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)
        with open(self.model_dir / "mlp_config.json", encoding="utf-8") as f:
            self.mlp_config = json.load(f)

        self.preprocessor_mlp = joblib.load(self.model_dir / "mlp_preprocessor.joblib")
        self.preprocessor_tabnet = joblib.load(self.model_dir / "tabnet_preprocessor.joblib")
        self.label_encoder = joblib.load(self.model_dir / "label_encoder.joblib")

        self.mlp = MLPModel(self.mlp_config["input_dim"], self.mlp_config["num_classes"])
        state = torch.load(self.model_dir / "mlp_model.pth", map_location=self.device)
        self.mlp.load_state_dict(state)
        self.mlp.eval()

        self.tabnet = TabNetClassifier()
        self.tabnet.load_model(str(self.model_dir / "tabnet_model.zip"))

    def get_form_fields(self):
        if not self.ready:
            return []
        numeric = self.metadata["numeric_features"]
        categorical = self.metadata["categorical_features"]
        fields = []
        num_transformer = self.preprocessor_mlp.named_transformers_["num"]
        medians = num_transformer.named_steps["imputer"].statistics_
        cat_transformer = self.preprocessor_mlp.named_transformers_["cat"]
        encoder = cat_transformer.named_steps["encoder"]
        for name, median in zip(numeric, medians):
            fields.append({"name": name, "label": name.replace("_", " ").title(), "kind": "number", "default": round(float(median), 3)})
        for name, options in zip(categorical, encoder.categories_):
            choices = [str(x) for x in options]
            fields.append({"name": name, "label": name.replace("_", " ").title(), "kind": "select", "options": choices, "default": choices[0] if choices else "Unknown"})
        return fields

    def predict(self, payload):
        columns = self.metadata["feature_columns"]
        frame = pd.DataFrame([[payload.get(col) for col in columns]], columns=columns)

        x_mlp = np.asarray(self.preprocessor_mlp.transform(frame), dtype=np.float32)
        with torch.no_grad():
            logits = self.mlp(torch.tensor(x_mlp, dtype=torch.float32))
            probs_mlp = torch.softmax(logits, dim=1).cpu().numpy()[0]

        x_tab = np.asarray(self.preprocessor_tabnet.transform(frame), dtype=np.float32)
        n_num = len(self.metadata["numeric_features"])
        n_cat = len(self.metadata["categorical_features"])
        if n_cat:
            x_tab[:, n_num:n_num + n_cat] += 1
        probs_tab = self.tabnet.predict_proba(x_tab)[0]
        explanation = []
        try:
            explanation_matrix, _ = self.tabnet.explain(x_tab)
            feature_names = self.metadata["numeric_features"] + self.metadata["categorical_features"]
            scores = explanation_matrix[0]
            top_indices = np.argsort(scores)[::-1][:6]
            explanation = [
                {"feature": feature_names[int(i)].replace("_", " ").title(), "importance": float(scores[int(i)])}
                for i in top_indices
            ]
        except Exception:
            explanation = []

        classes = self.label_encoder.classes_.tolist()
        def pack(probs):
            idx = int(np.argmax(probs))
            return {
                "prediction": str(classes[idx]),
                "confidence": float(probs[idx]) * 100,
                "probabilities": [{"label": str(label), "value": float(p) * 100} for label, p in zip(classes, probs)],
            }
        return {"mlp": pack(probs_mlp), "tabnet": pack(probs_tab), "explanation": explanation}

    def predict_batch(self, frame, size=2048):
        """Prediksi banyak baris sekaligus dengan alur yang sama seperti predict()."""
        data = frame[self.metadata["feature_columns"]]
        x_mlp = np.asarray(self.preprocessor_mlp.transform(data), dtype=np.float32)
        x_tab = np.asarray(self.preprocessor_tabnet.transform(data), dtype=np.float32)
        n_num = len(self.metadata["numeric_features"])
        x_tab[:, n_num:n_num + len(self.metadata["categorical_features"])] += 1
        with torch.no_grad():
            p_mlp = np.vstack([torch.softmax(self.mlp(torch.tensor(x_mlp[i:i + size])), 1).numpy()
                               for i in range(0, len(x_mlp), size)])
        p_tab = self.tabnet.predict_proba(x_tab)
        classes = self.label_encoder.classes_
        out = pd.DataFrame(index=frame.index)
        for name, p in (("mlp", p_mlp), ("tabnet", p_tab)):
            out[f"prediksi_{name}"] = classes[p.argmax(1)]
            out[f"keyakinan_{name}_%"] = (p.max(1) * 100).round(2)
        return out
