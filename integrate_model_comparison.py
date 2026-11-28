from pathlib import Path
import ast

APP_FILE = Path("app.py")
BACKUP_FILE = Path("app_backup_before_ml_integration.py")

if not APP_FILE.exists():
    raise SystemExit("ERROR: app.py not found. Run this script inside your AI-Resume-Analyzer project folder.")

source = APP_FILE.read_text(encoding="utf-8")

if "import json" not in source:
    source = source.replace("import calendar\n", "import calendar\nimport json\n", 1)

if "import pandas as pd" not in source:
    source = source.replace("import json\n", "import json\nimport pandas as pd\n", 1)

start_marker = "# =========================================================\n# MODEL COMPARISON\n# ========================================================="
end_marker = "# =========================================================\n# REPORTS\n# ========================================================="

if source.count(start_marker) != 1 or source.count(end_marker) != 1:
    raise SystemExit("ERROR: Could not uniquely locate the Model Comparison and Reports sections. app.py was not changed.")

start = source.index(start_marker)
end = source.index(end_marker)

new_model_section = '''# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":

  st.title("🤖 Model Comparison")
  st.caption(
      "Compare the performance of machine-learning models trained "
      "to classify career domains."
  )

  results_dir = Path("results")
  comparison_path = results_dir / "model_comparison.csv"
  summary_path = results_dir / "training_summary.json"

  if not comparison_path.exists() or not summary_path.exists():
    st.warning("Model evaluation files were not found.")
    st.write("Run the following command in your project terminal:")
    st.code("python -m src.model_training", language="powershell")

  else:
    try:
      comparison_df = pd.read_csv(comparison_path)
      with summary_path.open("r", encoding="utf-8") as summary_file:
        training_summary = json.load(summary_file)

      required_columns = [
          "Model",
          "Accuracy",
          "Precision",
          "Recall",
          "F1-Score",
          "Weighted F1-Score",
      ]

      missing_columns = [
          column for column in required_columns
          if column not in comparison_df.columns
      ]

      if missing_columns:
        st.error(
            "The model comparison CSV is missing these columns: "
            + ", ".join(missing_columns)
        )
      elif comparison_df.empty:
        st.warning("The model comparison file does not contain any results.")
      else:
        comparison_df = comparison_df.sort_values(
            by="Accuracy", ascending=False
        ).reset_index(drop=True)

        best_model_name = training_summary.get(
            "best_model", comparison_df.iloc[0]["Model"]
        )
        best_model_rows = comparison_df[
            comparison_df["Model"] == best_model_name
        ]

        if best_model_rows.empty:
          best_model_rows = comparison_df.iloc[[0]]

        best_model = best_model_rows.iloc[0]

        st.subheader("Best Performing Model")
        st.success(f"Best Model: {best_model_name}")

        metric_columns = st.columns(5)
        metric_columns[0].metric(
            "Accuracy", f"{best_model['Accuracy'] * 100:.2f}%"
        )
        metric_columns[1].metric(
            "Precision", f"{best_model['Precision'] * 100:.2f}%"
        )
        metric_columns[2].metric(
            "Recall", f"{best_model['Recall'] * 100:.2f}%"
        )
        metric_columns[3].metric(
            "F1-Score", f"{best_model['F1-Score'] * 100:.2f}%"
        )
        metric_columns[4].metric(
            "Weighted F1", f"{best_model['Weighted F1-Score'] * 100:.2f}%"
        )

        st.divider()
        st.subheader("Model Performance Comparison")
        st.caption(
            "All values below are calculated from the saved test-set evaluation."
        )

        display_df = comparison_df.copy()
        for column in required_columns[1:]:
          display_df[column] = (display_df[column] * 100).round(2)

        st.dataframe(
            display_df.rename(columns={
                "Accuracy": "Accuracy (%)",
                "Precision": "Precision (%)",
                "Recall": "Recall (%)",
                "F1-Score": "F1-Score (%)",
                "Weighted F1-Score": "Weighted F1 (%)",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Accuracy by Model")
        accuracy_chart = comparison_df.set_index("Model")[["Accuracy"]].copy()
        accuracy_chart["Accuracy"] = accuracy_chart["Accuracy"] * 100
        st.bar_chart(accuracy_chart, y="Accuracy")

        st.divider()
        st.subheader("Training Dataset Details")

        detail_columns = st.columns(4)
        total_records = training_summary.get("total_records", "N/A")
        training_records = training_summary.get("training_records", "N/A")
        testing_records = training_summary.get("testing_records", "N/A")

        detail_columns[0].metric(
            "Total Records",
            f"{total_records:,}" if isinstance(total_records, int) else total_records
        )
        detail_columns[1].metric(
            "Training Records",
            f"{training_records:,}" if isinstance(training_records, int) else training_records
        )
        detail_columns[2].metric(
            "Testing Records",
            f"{testing_records:,}" if isinstance(testing_records, int) else testing_records
        )
        detail_columns[3].metric(
            "Career Domains", training_summary.get("career_domains", "N/A")
        )

        st.write(
            "**Target column:**",
            training_summary.get("target_column", "N/A")
        )
        st.write(
            "**Evaluation method:**",
            training_summary.get("evaluation_method", "N/A")
        )
        st.write(
            "**Random state:**",
            training_summary.get("random_state", "N/A")
        )

        st.subheader("Models Evaluated")
        model_descriptions = {
            "Logistic Regression":
                "A linear classification model used as a baseline.",
            "Decision Tree":
                "A tree-based model that learns decision rules from the data.",
            "Random Forest":
                "An ensemble model that combines multiple decision trees.",
            "Support Vector Machine":
                "A classification model that separates classes using decision boundaries.",
        }

        for _, row in comparison_df.iterrows():
          model_name = row["Model"]
          with st.container(border=True):
            st.markdown(f"**{model_name}**")
            st.write(
                model_descriptions.get(
                    model_name, "A machine-learning classification model."
                )
            )
            st.progress(float(row["Accuracy"]))
            st.caption(f"Test accuracy: {row['Accuracy'] * 100:.2f}%")

        st.info(
            "The model predicts the career-domain label (Field) from "
            "career-related text columns in the dataset. Evaluation uses a "
            "stratified 80/20 train-test split. The dataset contains curated "
            "career-path records; these scores do not measure job-placement "
            "success and do not guarantee the same accuracy on real-world resumes."
        )

    except Exception as error:
      st.error(f"Unable to load model evaluation results: {error}")
      st.caption(
          "Check that results/model_comparison.csv and "
          "results/training_summary.json are present and valid."
      )


'''

updated_source = source[:start] + new_model_section + source[end:]

try:
    ast.parse(updated_source)
except SyntaxError as error:
    raise SystemExit(
        f"ERROR: Updated app.py failed syntax validation: {error}. "
        "Your original app.py has not been changed."
    )

if not BACKUP_FILE.exists():
    BACKUP_FILE.write_text(source, encoding="utf-8")

APP_FILE.write_text(updated_source, encoding="utf-8")

print("SUCCESS: Model Comparison page integrated.")
print(f"Original backup: {BACKUP_FILE}")
print("Updated file: app.py")
print("Python syntax check: PASSED")
print("Dashboard and all other pages were preserved.")
