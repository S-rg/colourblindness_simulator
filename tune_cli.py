from __future__ import annotations
import argparse
import sys
import numpy as np

import profiles
from tuner import CalibrationSession, AXIS_METADATA


def print_color_card_ansi(r: int, g: int, b: int, label: str) -> str:
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    fg = "0;0;0" if lum > 128 else "255;255;255"
    return f"\033[48;2;{r};{g};{b}m\033[38;2;{fg}m  [{label}]  \033[0m"


def show_cards_opencv(cards: list[dict], title: str = "Odd-One-Out (1, 2, or 3)"):
    try:
        import cv2
    except ImportError:
        return

    h, w = 220, 220
    gap = 20
    canvas = np.zeros((h + 60, (w * 3) + (gap * 4), 3), dtype=np.uint8)
    canvas[:] = (30, 30, 35)

    for i, card in enumerate(cards):
        x1 = gap + i * (w + gap)
        x2 = x1 + w
        y1 = 20
        y2 = y1 + h

        bgr = (card["b"], card["g"], card["r"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 70, 80), 2)

        text = f"[{i + 1}]"
        cv2.putText(
            canvas,
            text,
            (x1 + (w // 2) - 20, y2 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (230, 230, 240),
            2,
            cv2.LINE_AA,
        )

    cv2.imshow(title, canvas)


def run_cli_calibration(user_name: str, use_gui: bool = False, axes: list[str] = None):
    axes = axes or ["deutan", "protan", "tritan"]
    session = CalibrationSession(user_name=user_name, axes=axes)

    print("\n" + "=" * 60)
    print("           Color Vision Calibration Tool")
    print("=" * 60)
    print(f"User: {user_name}")
    print("Instructions: On each step, 3 color cards are shown.")
    print("Two cards match in colour, and one has a slightly different hue.")
    print("Brightness varies between cards on purpose - ignore it and judge colour only.")
    print("Type 1, 2, or 3 to pick the card that looks different.")
    print("Type 'q' to quit anytime.\n")

    while not session.is_complete():
        trial = session.get_current_trial()

        cards = trial["cards"]

        if use_gui:
            show_cards_opencv(cards)

        card_line_top = "   "
        card_line_mid = "   "
        card_line_bot = "   "

        for i, card in enumerate(cards):
            r, g, b = card["r"], card["g"], card["b"]
            card_line_top += print_color_card_ansi(r, g, b, "     ") + "    "
            card_line_mid += print_color_card_ansi(r, g, b, f"  {i+1}  ") + "    "
            card_line_bot += print_color_card_ansi(r, g, b, "     ") + "    "

        print(f"\nTrial #{trial['trial_id']} ({int(trial['progress'] * 100)}% done)")
        print(card_line_top)
        print(card_line_mid)
        print(card_line_bot)

        while True:
            try:
                choice = input("\nWhich card looks different? (1, 2, 3) or '0' if you can't tell: ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print("\nAborted.")
                return

            if choice == "q":
                print("\nCancelled by user.")
                return

            if choice in ("1", "2", "3"):
                idx = int(choice) - 1
                break
            elif choice in ("0", "c", "cant", "can't", "n", "none"):
                idx = -1
                break
            print("Please enter 1, 2, 3, or 0 if you can't tell.")

        feedback = session.submit_answer(idx)

        if feedback["is_correct"]:
            print(f"  [Correct] Card {feedback['correct_index'] + 1} was the target.")
        elif idx == -1:
            print(f"  [Can't tell] Card {feedback['correct_index'] + 1} was the target.")
        else:
            print(f"  [Incorrect] Card {feedback['correct_index'] + 1} was the target.")

    if use_gui:
        try:
            import cv2
            cv2.destroyAllWindows()
        except ImportError:
            pass

    summary = session.get_summary()
    print("\n" + "=" * 60)
    print("                Results Summary")
    print("=" * 60)
    print(f"User:           {summary['user_name']}")
    print(f"Result:         {summary['display_deficiency']}")
    print(f"Severity:       {int(summary['severity'] * 100)}%")
    print("\nDiscrimination thresholds:")
    for ax, th in summary["thresholds"].items():
        name = AXIS_METADATA.get(ax, {}).get("name", ax)
        print(f"  {name:20s}: {th:.4f} (severity {int(summary['severities_by_axis'][ax]*100)}%)")

    sim_params = summary["simulation"]
    print(f"\nSimulation model (linear sRGB, mix {sim_params['mix']:.2f}):")
    mats = [sim_params["h1"]] if sim_params["h1"] == sim_params["h2"] else [sim_params["h1"], sim_params["h2"]]
    for mat in mats:
        for row in np.array(mat):
            print(f"  [ {row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f} ]")
        print()

    try:
        saved_profile = profiles.save_profile(user_name, summary)
    except profiles.ProfileExistsError:
        answer = input(f"A profile named '{profiles.sanitize_profile_name(user_name)}' exists. Overwrite? [y/N] ")
        if answer.strip().lower() != "y":
            print("Not saved.")
            return
        saved_profile = profiles.save_profile(user_name, summary, overwrite=True)
    print(f"\nSaved profile to profiles/{saved_profile['profile_name']}.json")
    print("To simulate an image with this profile:")
    print(f"  python sim.py --image input.png --profile {saved_profile['profile_name']} --out output.png\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Color vision discrimination calibration CLI.")
    parser.add_argument("--name", default="user", help="Participant name or identifier.")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open an OpenCV desktop window to display color cards.",
    )
    parser.add_argument(
        "--axes",
        nargs="+",
        default=["deutan", "protan", "tritan"],
        choices=["deutan", "protan", "tritan"],
        help="Axes to test (default: deutan protan tritan).",
    )
    args = parser.parse_args()

    run_cli_calibration(user_name=args.name, use_gui=args.gui, axes=args.axes)
