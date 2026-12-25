import hashlib
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from controller.vision_controller import (
    DEFAULT_LAYOUT,
    draw_roi_overlay,
    export_records_to_excel,
    get_local_dataset_summary,
    get_ml_backend_status,
    get_models,
    load_layout_config,
    pdf_renderer_available,
    process_and_predict_sheet,
    recalculate_record,
    slice_and_save_dataset_boxes,
    slice_cells_from_image,
    save_layout_config,
    trigger_model_training,
    uploaded_file_to_image_paths,
)
from model.cnn_model import MARKS_MODEL_PATH, CHOICE_MODEL_PATH, ensure_project_directories


@st.cache_resource
def cached_models():
    try:
        return get_models()
    except (ImportError, OSError, EOFError, ValueError) as exc:
        st.session_state["model_load_error"] = str(exc)
        return None, None, None, None


@st.cache_data(max_entries=16, show_spinner=False)
def _render_file_pages_cached(file_bytes, filename):
    page_paths = uploaded_file_to_image_paths(file_bytes, filename)
    base_name, extension = os.path.splitext(filename)
    is_pdf = extension.lower() == ".pdf"
    expanded = []
    for page_index, image_path in enumerate(page_paths, start=1):
        sheet_name = (
            f"{base_name}_page_{page_index:03d}.png"
            if is_pdf
            else filename
        )
        expanded.append((sheet_name, image_path, filename, page_index if is_pdf else ""))
    return expanded


def _expand_uploaded_files(uploaded_files):
    sheets = []
    failed_files = []
    for uploaded_file in uploaded_files:
        try:
            pages = _render_file_pages_cached(
                uploaded_file.getvalue(), uploaded_file.name
            )
            sheets.extend(pages)
        except Exception as exc:
            failed_files.append(uploaded_file.name)
            st.error(f"Could not process '{uploaded_file.name}': {exc}")
    st.session_state["_upload_failure_count"] = len(failed_files)
    return sheets


def _reset_roi_sliders():
    st.session_state["auto_align"] = True
    st.session_state["red_thresh"] = 18
    st.session_state["grid_y_range"] = DEFAULT_LAYOUT["grid_y"]
    st.session_state["part_a_x_range"] = DEFAULT_LAYOUT["part_a_x"]
    st.session_state["choice_x_range"] = DEFAULT_LAYOUT["choice_x"]
    st.session_state["sub_mark_x_range"] = DEFAULT_LAYOUT["sub_mark_x"]
    st.session_state["written_x_range"] = DEFAULT_LAYOUT["written_total_x"]
    st.session_state["written_y_range"] = DEFAULT_LAYOUT["written_total_y"]


def _model_signature():
    parts = []
    for path in (MARKS_MODEL_PATH, CHOICE_MODEL_PATH):
        parts.append(os.path.getmtime(path) if os.path.isfile(path) else 0.0)
    return tuple(parts)


def _clamp_slider_pair(pair, min_val, max_val, min_span=0.02):
    lo = max(min_val, min(max_val - min_span, float(pair[0])))
    hi = max(lo + min_span, min(max_val, float(pair[1])))
    return (round(lo, 3), round(hi, 3))


def _init_sidebar_defaults():
    try:
        saved = load_layout_config()
    except (OSError, ValueError) as exc:
        saved = DEFAULT_LAYOUT
        st.sidebar.warning(f"Could not load saved ROI layout; using defaults: {exc}")
    st.session_state.setdefault("auto_align", True)
    st.session_state.setdefault("red_thresh", 18)
    st.session_state.setdefault("grid_y_range", _clamp_slider_pair(saved["grid_y"], 0.25, 0.95))
    st.session_state.setdefault("part_a_x_range", _clamp_slider_pair(saved["part_a_x"], 0.05, 0.55))
    st.session_state.setdefault("choice_x_range", _clamp_slider_pair(saved["choice_x"], 0.25, 0.60))
    st.session_state.setdefault("sub_mark_x_range", _clamp_slider_pair(saved["sub_mark_x"], 0.30, 0.75))
    st.session_state.setdefault("written_x_range", _clamp_slider_pair(saved["written_total_x"], 0.40, 0.98))
    st.session_state.setdefault("written_y_range", _clamp_slider_pair(saved["written_total_y"], 0.25, 0.95))


def _build_red_ink_strip(image, layout, red_thresh, auto_align):
    cells = slice_cells_from_image(
        image, layout=layout, red_threshold=red_thresh, auto_align=auto_align
    )
    ordered_keys = [
        *[f"Q{q}" for q in range(1, 11)],
        "Q11_Choice", "Q11",
        "Q12_Choice", "Q12_i", "Q12_ii",
        "Q13_Choice", "Q13_i", "Q13_ii",
        "Q14_Choice", "Q14_i", "Q14_ii",
        "Written_Total",
    ]
    tiles = []
    for key in ordered_keys:
        cell = cells.get(key)
        if cell is None:
            continue
        mask = cell["mask"]
        tile = np.full((52, 46, 3), 248, dtype=np.uint8)
        cv2.rectangle(tile, (0, 0), (45, 51), (203, 213, 225), 1)
        if np.count_nonzero(mask) > 0:
            # Show red ink on clean white tile
            inv = cv2.resize(mask, (28, 28), interpolation=cv2.INTER_NEAREST)
            region = tile[18:46, 9:37]
            ink_px = inv > 25
            region[ink_px] = (20, 30, 220)  # BGR red ink
        short = key.replace("_Choice", "c").replace("Written_Total", "TOT")
        cv2.putText(
            tile, short, (3, 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (30, 41, 59), 1, cv2.LINE_AA,
        )
        tiles.append(tile)
    if not tiles:
        return None
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    blank = np.full((52, 46, 3), 255, dtype=np.uint8)
    while len(tiles) < rows * cols:
        tiles.append(blank)
    grid_rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    return np.vstack(grid_rows)


def render_app():
    ensure_project_directories()
    st.set_page_config(
        page_title="KEC Offline CAT Marks Scanner",
        page_icon=":material/document_scanner:",
        layout="wide",
    )
    _init_sidebar_defaults()

    with st.sidebar:
        st.title("KEC CAT Scanner")
        st.caption("Architecture: Model-View-Controller (MVC)")
        st.success("Offline Mode • HOG + SVM • Zero Tokens / APIs")
        if pdf_renderer_available():
            st.success("Local PDF rendering ready (unlimited pages)")
        else:
            st.warning(
                "PDFs are selectable, but PyMuPDF is missing in this environment. "
                "Install it from a local wheel or upload PNG/JPG pages."
            )

        models_tuple = cached_models()
        marks_model, _, choice_model, _ = models_tuple
        ml_status = get_ml_backend_status()
        if not ml_status["available"]:
            st.warning(
                "ML classifier unavailable (`scikit-learn` blocked by Application Control). "
                "Offline heuristic mask estimation is active."
            )
        elif marks_model is not None and choice_model is not None:
            st.success("Local marks & choice models loaded")
        elif marks_model is not None:
            st.info("Local marks model loaded (run Tab 3 to add choice model)")
        else:
            st.warning("Model not trained yet — run Tab 3 or 'python main.py train'")
        if st.session_state.get("model_load_error"):
            st.error(f"Could not load a saved local model: {st.session_state['model_load_error']}")

        st.divider()
        st.subheader("ROI & Red-Ink Alignment")
        auto_align = st.checkbox(
            "Auto-align boxes to printed table",
            key="auto_align",
            help="Automatically deskews each scan and snaps boxes to the printed KEC grid; sliders fine-tune the aligned boxes.",
        )
        red_thresh = st.slider("Red-ink sensitivity", 8, 45, key="red_thresh")
        grid_y = st.slider("Grid vertical range (Q1–Q10)", 0.25, 0.95, key="grid_y_range", step=0.005)
        part_a_x = st.slider("Part A marks horizontal range", 0.05, 0.55, key="part_a_x_range", step=0.005)
        choice_x = st.slider("Either/Or choice horizontal range", 0.25, 0.60, key="choice_x_range", step=0.005)
        sub_mark_x = st.slider("Part B/C marks horizontal range", 0.30, 0.75, key="sub_mark_x_range", step=0.005)
        written_x = st.slider("Written-total ROI horizontal range", 0.40, 0.98, key="written_x_range", step=0.005)
        written_y = st.slider("Written-total ROI vertical range", 0.25, 0.95, key="written_y_range", step=0.005)
        st.button(
            "Reset ROI defaults",
            icon=":material/restart_alt:",
            on_click=_reset_roi_sliders,
            width="stretch",
        )

    custom_layout = {
        "part_a_x": part_a_x,
        "choice_x": choice_x,
        "sub_mark_x": sub_mark_x,
        "grid_y": grid_y,
        "written_total_x": written_x,
        "written_total_y": written_y,
    }
    with st.sidebar:
        if st.button("Save ROI layout", icon=":material/save:", key="save_roi_layout"):
            try:
                layout_path = save_layout_config(custom_layout)
                st.success(f"Saved layout to `{layout_path}`.")
            except OSError as exc:
                st.error(f"Could not save ROI layout: {exc}")

    st.title("Offline CAT Answer Booklet Marks Scanner & Excel Converter")
    st.caption(
        "KEC 60-mark pattern: Part A 10 x 2 = 20 | Part B Q11 1 x 8 = 8 (Either/Or) | "
        "Part C 2 x 16 = 32 (choose up to two of Q12-Q14, i + ii each up to 8)."
    )
    tab1, tab2, tab3 = st.tabs([
        "1️⃣ Scan & Export Excel",
        "2️⃣ Slice Boxes for Dataset",
        "3️⃣ Train Local Model",
    ])

    with tab1:
        uploaded_files = st.file_uploader(
            "Upload CAT front-page photos or PDFs (unlimited sheets/pages)",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True,
            key="scan_uploader",
        )
        if not uploaded_files:
            st.info(
                "Upload one or more JPG, PNG, or multi-page PDF files above to extract marks, "
                "validate KEC 60-mark rules, edit inline, and export CAT_Marks_Export.xlsx.",
                icon=":material/upload_file:",
            )
        else:
            upload_digest = hashlib.sha256()
            for file_index, uploaded_file in enumerate(uploaded_files):
                upload_digest.update(str(file_index).encode("ascii"))
                upload_digest.update(uploaded_file.name.encode("utf-8", errors="replace"))
                upload_digest.update(uploaded_file.getvalue())
            upload_sig = upload_digest.hexdigest()[:12]
            layout_sig = tuple((k, round(v[0], 4), round(v[1], 4)) for k, v in sorted(custom_layout.items()))
            scan_key = (upload_sig, layout_sig, int(red_thresh), bool(auto_align), _model_signature())

            with st.spinner("Rendering local PDFs and preparing sheets..."):
                sheets = _expand_uploaded_files(uploaded_files)

            st.caption(
                f"Prepared {len(sheets)} image/page(s) from {len(uploaded_files)} upload(s); "
                f"{st.session_state.get('_upload_failure_count', 0)} file(s) failed."
            )
            if sheets:
                if st.session_state.get("_last_scan_key") != scan_key:
                    records = []
                    progress = st.progress(0.0, text="Scanning uploaded sheets offline...")
                    total_sheets = len(sheets)
                    for idx, (sheet_name, image_path, source_file, pdf_page) in enumerate(sheets):
                        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
                        if image is None:
                            st.error(f"Could not read rendered sheet '{image_path}'.")
                            continue
                        records.append(
                            process_and_predict_sheet(
                                image,
                                custom_layout,
                                red_thresh,
                                models_tuple,
                                sheet_name,
                                auto_align=auto_align,
                                source_file=source_file,
                                pdf_page=pdf_page,
                            )
                        )
                        if (idx + 1) % 5 == 0 or idx + 1 == total_sheets:
                            progress.progress(
                                (idx + 1) / total_sheets,
                                text=f"Scanned {idx + 1} / {total_sheets} sheet(s)...",
                            )
                    progress.empty()
                    st.session_state["_last_scan_key"] = scan_key
                    st.session_state["_scanned_df"] = pd.DataFrame(records)

                base_df = st.session_state.get("_scanned_df", pd.DataFrame())

                with st.expander("ROI alignment & red-ink isolation preview", expanded=True):
                    sheet_labels = [f"{i + 1}. {item[0]}" for i, item in enumerate(sheets)]
                    selected_idx = st.selectbox(
                        "Preview sheet",
                        options=list(range(len(sheets))),
                        format_func=lambda idx: sheet_labels[idx],
                        key="preview_sheet_idx",
                    )
                    _, preview_path, _, _ = sheets[selected_idx]
                    preview_src = cv2.imread(preview_path, cv2.IMREAD_COLOR)
                    if preview_src is None:
                        st.error(f"Could not read preview page '{preview_path}'.")
                    else:
                        col_overlay, col_masks = st.columns([3, 2], vertical_alignment="top")
                        with col_overlay:
                            preview_img = draw_roi_overlay(
                                preview_src, layout=custom_layout, auto_align=auto_align
                            )
                            st.image(
                                cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                                width="stretch",
                                caption="Aligned ROI overlay (Green: Part A, Orange: Choice, Blue: Part B/C, Red: Written Total)",
                                alt=f"Aligned ROI bounding boxes overlaid on {sheets[selected_idx][0]}",
                            )
                        with col_masks:
                            st.markdown("**Isolated red-ink cells (printed lines removed)**")
                            strip = _build_red_ink_strip(
                                preview_src, custom_layout, red_thresh, auto_align
                            )
                            if strip is not None:
                                st.image(
                                    cv2.cvtColor(strip, cv2.COLOR_BGR2RGB),
                                    width="stretch",
                                    caption="28x28 normalized red-ink regions per cell",
                                    alt=f"Extracted red-ink cell masks for {sheets[selected_idx][0]}",
                                )

                if not base_df.empty:
                    if not ml_status["available"]:
                        st.warning(
                            "Offline heuristic estimation is active because `scikit-learn` is blocked by "
                            "Windows Application Control (`_isfinite.cp312-win_amd64.pyd`). No fake ML accuracy is reported. "
                            "Marks and a/b choices below were auto-estimated from red-ink masks within KEC limits "
                            "(AUTO-ESTIMATED); review inline and check 'Operator verified extraction' to finalize.",
                            icon=":material/warning:",
                        )
                    elif marks_model is None:
                        st.info(
                            "No trained HOG + SVM marks model is loaded yet — offline heuristic mask estimation is active "
                            "(no fake ML accuracy is reported). Review auto-estimated marks inline below.",
                            icon=":material/info:",
                        )
                    st.info(
                        "Edit any Roll No, Student Name, marks, Either/Or choices, or Written_Total inline below. "
                        "Totals and KEC verification status recalculate automatically.",
                        icon=":material/edit_note:",
                    )
                    editor_input_df = base_df.copy()
                    for num_col in [*[f"Q{q}" for q in range(1, 11)], "Q11", "Q12_i", "Q12_ii", "Q13_i", "Q13_ii", "Q14_i", "Q14_ii", "Written_Total"]:
                        if num_col in editor_input_df.columns:
                            editor_input_df[num_col] = pd.to_numeric(
                                editor_input_df[num_col], errors="coerce"
                            )
                    if "Manual_Reviewed" in editor_input_df.columns:
                        editor_input_df["Manual_Reviewed"] = (
                            editor_input_df["Manual_Reviewed"].fillna(False).astype(bool)
                        )
                    choices = st.column_config.SelectboxColumn(
                        "Either/Or", options=["-", "a", "b"], required=True
                    )
                    column_config = {
                        "Roll_No": st.column_config.TextColumn("Roll No"),
                        "Student_Name": st.column_config.TextColumn("Student Name"),
                        "Course_Code": st.column_config.TextColumn("Course Code"),
                        **{
                            f"Q{question}": st.column_config.NumberColumn(
                                f"Q{question} / 2", min_value=0, max_value=2, step=1
                            )
                            for question in range(1, 11)
                        },
                        "Q11": st.column_config.NumberColumn(
                            "Q11 / 8", min_value=0, max_value=8, step=1
                        ),
                        **{
                            f"Q{question}_Choice": choices
                            for question in range(11, 15)
                        },
                        **{
                            f"Q{question}_{subpart}": st.column_config.NumberColumn(
                                f"Q{question} {subpart} / 8", min_value=0, max_value=8, step=1
                            )
                            for question in range(12, 15)
                            for subpart in ("i", "ii")
                        },
                        "Written_Total": st.column_config.NumberColumn(
                            "Written_Total / 60", min_value=0, max_value=60, step=1
                        ),
                        "Manual_Reviewed": st.column_config.CheckboxColumn(
                            "Operator verified extraction", default=False
                        ),
                        "_Low_Confidence": None,
                        "_Manual_Review": None,
                        "_Heuristic_Estimated": None,
                    }
                    totals_columns = [
                        "Part_A_Total (20)", "Part_B_Total (8)", "Part_C_Total (32)",
                        "Part_BC_Total (40)", "Calculated_Total (60)", "Verification_Status",
                        "Source_File", "PDF_Page", "_Low_Confidence", "_Manual_Review",
                        "_Heuristic_Estimated",
                    ]
                    editor_key = f"marks_editor_{hashlib.sha256(str(scan_key).encode()).hexdigest()[:10]}"
                    edited_df = st.data_editor(
                        editor_input_df,
                        key=editor_key,
                        width="stretch",
                        num_rows="dynamic",
                        column_config=column_config,
                        disabled=totals_columns,
                        alt="Editable KEC 60-mark sheet table",
                    )

                    checked_records, row_errors = [], []
                    for row_index, record in enumerate(edited_df.to_dict(orient="records"), start=1):
                        checked, errors = recalculate_record(record)
                        checked_records.append(checked)
                        if errors:
                            row_errors.append((row_index, errors))

                    verified_count = sum(
                        1 for row in checked_records if row.get("Verification_Status") == "VERIFIED"
                    )
                    mismatch_count = sum(
                        1 for row in checked_records
                        if "CHECK MISMATCH" in str(row.get("Verification_Status", ""))
                    )
                    review_count = sum(
                        1 for row in checked_records
                        if row.get("Verification_Status") in (
                            "LOW CONFIDENCE", "MANUAL REVIEW REQUIRED"
                        ) or str(row.get("Verification_Status", "")).startswith("AUTO-ESTIMATED")
                    )
                    invalid_count = sum(
                        1 for row in checked_records
                        if row.get("Verification_Status") == "INVALID MARKS"
                    )
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Total sheets", len(checked_records), border=True, height="stretch")
                    k2.metric("Verified", verified_count, border=True, height="stretch")
                    k3.metric("Check mismatch", mismatch_count, border=True, height="stretch")
                    k4.metric("Manual review", review_count, border=True, height="stretch")
                    k5.metric("Invalid marks", invalid_count, border=True, height="stretch")

                    results_df = pd.DataFrame(checked_records)
                    st.dataframe(
                        results_df[
                            [
                                "Roll_No", "Part_A_Total (20)", "Part_B_Total (8)",
                                "Part_C_Total (32)", "Calculated_Total (60)",
                                "Written_Total", "Verification_Status",
                            ]
                        ],
                        width="stretch",
                        hide_index=True,
                        alt="Recalculated KEC totals and written-total verification summary",
                    )
                    for row_index, errors in row_errors:
                        st.error(f"Row {row_index}: " + " ".join(errors))
                    if mismatch_count:
                        st.warning(
                            f"{mismatch_count} sheet(s) have a mismatched written total "
                            "(marked CHECK MISMATCH in the Excel workbook)."
                        )
                    if review_count:
                        st.info(
                            f"{review_count} sheet(s) are flagged AUTO-ESTIMATED / MANUAL REVIEW REQUIRED "
                            "in the exported workbook until verified by the operator."
                        )
                    excel_bytes = export_records_to_excel(checked_records)
                    st.download_button(
                        label="Download CAT_Marks_Export.xlsx",
                        data=excel_bytes,
                        file_name="CAT_Marks_Export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/download:",
                        type="primary",
                    )

    with tab2:
        st.write(
            "Upload local sheets or PDFs. Raw crops, red masks, Written Total crops, "
            "ROI previews, and a JSON manifest are saved under `data/cropped_boxes/`. "
            "Review and label masks in Tab 3."
        )
        ds_files = st.file_uploader(
            "Upload exam sheets or PDFs to slice boxes",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True,
            key="slice_up",
        )
        if st.button("Slice boxes", icon=":material/content_cut:", key="slice_btn") and ds_files:
            with st.spinner("Rendering local PDFs and slicing aligned red-ink boxes..."):
                sheets = _expand_uploaded_files(ds_files)
                total_boxes = 0
                for sheet_name, image_path, _, _ in sheets:
                    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
                    if image is None:
                        st.error(f"Could not read rendered sheet '{image_path}'.")
                        continue
                    total_boxes += slice_and_save_dataset_boxes(
                        image, sheet_name, custom_layout, red_thresh, auto_align=auto_align
                    )
            if sheets:
                st.success(
                    f"Saved {total_boxes} masks from {len(sheets)} sheet(s)/page(s) to "
                    "`data/cropped_boxes/masks/`. Sort representative samples into labeled "
                    "folders, then retrain in Tab 3."
                )
                if st.session_state.get("_upload_failure_count", 0):
                    st.warning(
                        f"{st.session_state['_upload_failure_count']} upload(s) failed; see errors above."
                    )
        elif st.session_state.get("slice_btn") and not ds_files:
            st.warning("Upload at least one image or PDF before slicing.")

    with tab3:
        st.write(
            "Review and label sliced examiner-ink masks, then train local HOG + scikit-learn SVM models. "
            "Only real labeled samples are used; no synthetic fallback or fabricated accuracy is reported."
        )
        if not ml_status["available"]:
            st.warning(ml_status["reason"], icon=":material/admin_panel_settings:")
        masks_dir = os.path.join("data", "cropped_boxes", "masks")
        mask_files = sorted(
            name for name in os.listdir(masks_dir)
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        ) if os.path.isdir(masks_dir) else []
        if mask_files:
            st.subheader("Review and label a real crop")
            selected_mask = st.selectbox("Unlabeled sliced masks", mask_files, key="label_mask")
            mask_path = os.path.join(masks_dir, selected_mask)
            mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_image is None:
                st.error(f"Could not decode crop: {mask_path}")
            else:
                is_choice_crop = "_Choice" in selected_mask
                label_options = (
                    ["Select a label...", "a", "b", "empty"]
                    if is_choice_crop
                    else ["Select a label...", *[str(value) for value in range(17)], "empty"]
                )
                col_image, col_label = st.columns([1, 2])
                with col_image:
                    st.image(
                        mask_image,
                        caption=selected_mask,
                        width=160,
                        alt=f"Cropped red-ink mask preview for {selected_mask}",
                    )
                with col_label:
                    chosen_label = st.selectbox(
                        "Correct label (inspect before saving)",
                        label_options,
                        key=f"crop_label_{hashlib.sha256(selected_mask.encode()).hexdigest()[:10]}",
                    )
                    if st.button("Save labeled crop", key="save_labeled_crop"):
                        if chosen_label == "Select a label...":
                            st.warning("Choose the correct label before saving.")
                        else:
                            dataset_kind = "choices" if is_choice_crop else "digits"
                            target_dir = os.path.join(
                                "data", "dataset", dataset_kind, chosen_label
                            )
                            os.makedirs(target_dir, exist_ok=True)
                            digest = hashlib.sha256(
                                mask_image.tobytes() + selected_mask.encode("utf-8")
                            ).hexdigest()[:12]
                            output_path = os.path.join(
                                target_dir, f"{os.path.splitext(selected_mask)[0]}_{digest}.png"
                            )
                            if cv2.imwrite(output_path, mask_image):
                                st.success(f"Saved labeled sample to `{output_path}`.")
                            else:
                                st.error(f"Could not save labeled sample to `{output_path}`.")

        summary = get_local_dataset_summary()
        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.subheader("Digits dataset (`data/dataset/digits/`)")
                digit_total = sum(summary["digits"].values())
                st.metric("Labeled digit samples", digit_total)
                if summary["digits"]:
                    st.caption("Classes: " + ", ".join(f"{k}: {v}" for k, v in summary["digits"].items()))
                else:
                    st.caption("No labeled digit samples; marks model will remain unavailable.")
        with c_right:
            with st.container(border=True):
                st.subheader("Choices dataset (`data/dataset/choices/`)")
                choice_total = sum(summary["choices"].values())
                st.metric("Labeled choice samples", choice_total)
                if summary["choices"]:
                    st.caption("Classes: " + ", ".join(f"{k}: {v}" for k, v in summary["choices"].items()))
                else:
                    st.caption("No labeled choice samples; choice model will remain unavailable.")

        if st.button("Train / update offline model now", icon=":material/model_training:", type="primary", key="train_btn"):
            with st.spinner("Training local HOG + SVM models from labeled samples..."):
                st.session_state["_training_report"] = trigger_model_training()
            st.cache_resource.clear()
            st.rerun()
        report = st.session_state.pop("_training_report", None)
        if report:
            for key, title in (("marks", "Digit model"), ("choices", "Choice model")):
                result = report[key]
                if not result["trained"]:
                    st.warning(f"{title} not trained: {result['reason']}")
                elif result["accuracy"] is None:
                    st.success(
                        f"{title} trained on {result['samples']} real samples across "
                        f"{result['classes']} classes; evaluation set too small to report accuracy."
                    )
                else:
                    st.success(
                        f"{title} trained on {result['samples']} real samples across "
                        f"{result['classes']} classes; held-out accuracy {result['accuracy']:.1%}."
                    )
