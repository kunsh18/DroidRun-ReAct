import os
import sys
import asyncio
import argparse
import json
import subprocess
from typing import List, Dict, Any, Optional, Tuple
import re
import difflib
import time


# OpenAI Setup for ReAct Reasoning
from openai import AsyncOpenAI

REACT_SYSTEM_PROMPT = """You are an expert Android Automation Controller. 
Your goal is to achieve the USER GOAL by issuing precise, sequential UI commands.

### OPERATIONAL PROTOCOL
1. **Context Check**: Analyze "SCREEN" data. Are you in the right app?
2. **Action Verification**: Check "HISTORY". If your last action failed to change the screen, DO NOT repeat it. Change your strategy.
3. **Anchor Selection**: When tapping, you MUST identify the 'label' (text or description) of the element. This allows the system to find the button even if it moves.
4. **Verification**: Only issue DONE when you see definitive visual proof of completion.

### STRICT JSON SCHEMA (ONE action per step)
- {"action": "tap_by_index", "index": <int>, "label": "<string>"}
- {"action": "tap_coordinates", "x": <float 0-100>, "y": <float 0-100>}
- {"action": "input_text", "text": "<string>", "index": <int>, "label": "<string>"}
- {"action": "swipe", "start_x": 50, "start_y": 70, "end_x": 50, "end_y": 30}
- {"action": "long_press", "index": <int>, "label": "<string>"}
- {"action": "double_tap", "index": <int>, "label": "<string>"}
- {"action": "wait", "seconds": <int 1-5>}
- {"action": "back"} / {"action": "home"} / {"action": "app_switch"} / {"action": "press_enter"}
- {"action": "DONE"}

### CRITICAL RULES
- **The Label Requirement**: For ANY action involving an index (tap, input, long_press), you MUST include the "label" key with the exact text or content-desc you see in the UI layout.
- **Precision**: Use the provided (x%, y%) coordinates to guide your index choice.
- **Hallucination Guard**: Use ONLY the actions listed above. Do NOT use tap_by_text or click.

### OUTPUT FORMAT (VALID JSON ONLY)
{
  "thought_process": "I see the 'Search' button at index 5. Tapping it to proceed.",
  "action": "tap_by_index",
  "index": 5,
  "label": "Search"
}
"If you feel the need to tap text, find its index in the SCREEN data and use tap_by_index."
"""


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("WARNING: OPENAI_API_KEY not set - using heuristic fallbacks")
        return None
    return AsyncOpenAI(api_key=api_key)

# Android Action Space (based on AccessibilityNodeInfo API)
class AndroidActionSpace:
    """Android action space using AccessibilityNodeInfo capabilities"""

    CLICK_ACTIONS = [
        "tap_coordinates", "tap_by_index", "long_press", 
        "double_tap", "drag_and_drop"
    ]

    INPUT_ACTIONS = [
        "input_text", "clear_text", "set_text", "press_enter", 
        "delete_text", "hide_keyboard"
    ]

    NAVIGATION_ACTIONS = [
        "swipe", "fling", "back", "home", "app_switch", 
        "pinch_zoom", "wait"
    ]

    SYSTEM_ACTIONS = [
        "start_app", "volume_up", "volume_down", "screenshot", "lock_screen"
    ]

    @classmethod
    def get_all_actions(cls) -> List[str]:
        """Get complete Android action space"""
        return (
            cls.CLICK_ACTIONS + cls.INPUT_ACTIONS +
            cls.NAVIGATION_ACTIONS + cls.SYSTEM_ACTIONS
        )

    @classmethod
    def get_safe_actions(cls) -> List[str]:
        """Get actions that are generally safe to try"""
        return ["tap_coordinates", "tap_by_index", "swipe", "back", "home"]

    @classmethod
    def get_risky_actions(cls) -> List[str]:
        """Get actions that might have side effects"""
        return ["input_text", "start_app", "press_key", "clear_text", "set_text"]

# ------------------------------------------------------------------
# REACT MOBILE AGENT
# ------------------------------------------------------------------
class ReActMobileAgent:
    """
    ReAct (Reason + Act) Mobile Agent for Android automation.

    Uses a simple observe-reason-act-verify loop:
    1. Observe: Get current UI state
    2. Reason: Ask LLM for one immediate action
    3. Act: Execute the action immediately
    4. Verify: Wait and check if goal is achieved
    """

    def __init__(self, device_serial: str, llm_client=None):
        self.serial = device_serial
        self.llm_client = llm_client or get_openai_client()

        # Android action space
        self.action_space = AndroidActionSpace()

        # Device resolution for relative coordinates
        self.device_width = 1080  # Default, will be updated
        self.device_height = 1920  # Default, will be updated
        self.delays = {
        "observation": 1.2,    # Time to wait before taking a screenshot/dump
        "swipe_settle": 2.0,   # Heavy actions need more time for lists to stop moving
        "input_settle": 1.0,   # Time for keyboard to appear/disappear
        "stability_check": 0.5 # Interval for checking if UI has stopped changing
        }
        # Droidrun components
        self.tools_instance = None

        # ReAct state
        self.current_goal = ""
        self.step_count = 0
        self.max_steps = 30
        self.fallback_attempts = {}  # Track fallback strategy attempts
        self.fallback_counter = 0  # Persistent counter for fallback attempts
        self.scroll_counter = 0  # Counter for compass navigation heuristic

        # Stuck detection
        self.last_actions = []  # Track last 3 actions for pattern detection
        self.screen_states = []  # Track screen state hashes for loop detection

        print(f"Initializing ReAct Mobile Agent for device: {device_serial}")
        print(f"Action space: {len(self.action_space.get_all_actions())} actions available")

    async def _wait_for_ui_stability(self, timeout=5.0):
        """Polls the UI state until the XML dump is identical twice in a row."""
        print(f"  [Stability] Checking for UI settle (timeout: {timeout}s)...")
        start_time = time.time()
        last_xml = ""
        
        while time.time() - start_time < timeout:
            # 1. Get raw state from Droidrun
            # State index [1] is the XML string
            state = await self.tools_instance.get_state()
            
            if isinstance(state, tuple) and len(state) >= 2:
                current_xml = str(state[1]) 
                
                # 2. Compare current XML with the one from 0.6s ago
                if current_xml == last_xml and current_xml != "":
                    print("  [Stability] UI is stable (No changes detected).")
                    return True
                
                last_xml = current_xml
            
            # 3. Wait before checking again
            await asyncio.sleep(self.delays["stability_check"])
        
        print("  [Stability] UI still busy or timed out. Proceeding anyway.")
        return False

    def _save_debug_screenshot(self, x: int, y: int, action_name: str):
        """Saves a screenshot with a visual marker of the action taken."""
        try:
            import cv2
            import numpy as np
            
            # 1. Capture the screen via ADB
            cmd = f"adb -s {self.serial} shell screencap -p"
            process = subprocess.run(cmd.split(), capture_output=True)
            
            # 2. Convert to OpenCV image
            nparr = np.frombuffer(process.stdout, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is not None:
                # 3. Draw a Red Circle and Label
                # Parameters: (image, center, radius, color, thickness)
                cv2.circle(img, (x, y), 25, (0, 0, 255), -1) 
                cv2.putText(img, f"ACT: {action_name}", (50, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                
                # 4. Save to a debug folder
                if not os.path.exists("debug_runs"):
                    os.makedirs("debug_runs")
                
                filename = f"debug_runs/step_{self.step_count}_{int(time.time())}.jpg"
                cv2.imwrite(filename, img)
                print(f"  [Debug] Screenshot saved: {filename}")
                
        except Exception as e:
            print(f"  [Debug Error] Failed to save visual debug: {e}")
    # ------------------------------------------------------------------
    # DEVICE MANAGEMENT
    # ------------------------------------------------------------------
    async def _get_device_resolution(self) -> Tuple[int, int]:
        """Get actual device screen resolution using wm size."""
        try:
            result = await asyncio.create_subprocess_shell(
                f"adb -s {self.serial} shell wm size",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await result.communicate()

            if result.returncode == 0:
                output = stdout.decode().strip()
                # Parse "Physical size: 1080x1920" or similar
                match = re.search(r'(\d+)x(\d+)', output)
                if match:
                    width, height = int(match.group(1)), int(match.group(2))
                    print(f"Device resolution: {width}x{height}")
                    return width, height

        except Exception as e:
            print(f"Failed to get device resolution: {e}")

        # Fallback to defaults
        print("Using default resolution: 1080x1920")
        return 1080, 1920
    # ------------------------------------------------------------------
    # DEVICE HELPERS
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # DEVICE HELPERS
    # ------------------------------------------------------------------
    async def _is_keyboard_visible(self) -> bool:
        """Check if the soft keyboard is actually visible on the device using ADB."""
        try:
            # We use an async subprocess to avoid blocking the event loop
            cmd = f"adb -s {self.serial} shell dumpsys window | grep mInputMethodWindowVisible"
            process = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await process.communicate()
            return "true" in stdout.decode().lower()
        except Exception:
            return False

    def get_relative_coords(self, x_percent: float, y_percent: float) -> Tuple[int, int]:
        """Convert percentage coordinates to absolute pixel coordinates."""
        x = int(self.device_width * x_percent / 100)
        y = int(self.device_height * y_percent / 100)
        return x, y

    # ------------------------------------------------------------------
    # DROIDRUN INITIALIZATION
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # FIXED INITIALIZATION & IMPORT LOGIC
    # ------------------------------------------------------------------
    async def initialize_droidrun_components(self):
        """Initialize Droidrun tools and get device resolution."""

        if not os.path.exists("debug_runs"):
            os.makedirs("debug_runs")
            print("  [Init] Created 'debug_runs' folder for visual debugging.")
        try:
            import sys

            # 1. Setup Paths: Ensure the script's directory is in python path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            if current_dir not in sys.path:
                sys.path.append(current_dir)

            # 2. Debugging: Check if folder exists
            droidrun_path = os.path.join(current_dir, "droidrun")
            if not os.path.exists(droidrun_path):
                print(f"\n[CRITICAL ERROR] 'droidrun' folder not found in: {current_dir}")
                print("Please run: git clone https://github.com/D-roid/droidrun.git\n")
                sys.exit(1)

            # 3. Dynamic Import (Tries standard structure)
            try:
                # Try the standard import first
                print("Trying import: from droidrun.tools.android.adb import AdbTools")
                from droidrun.tools.android.adb import AdbTools
                print("Primary import successful")
            except ImportError as e1:
                print(f"Primary import failed: {e1}")
                # Fallback: Sometimes needed if folder structure is nested
                try:
                    print("Trying fallback import: from droidrun.droidrun.tools.android.adb import AdbTools")
                    from droidrun.droidrun.tools.android.adb import AdbTools
                    print("Fallback import successful")
                except ImportError as e2:
                    print(f"\n[IMPORT ERROR] Could not import AdbTools.")
                    print(f"Primary error: {e1}")
                    print(f"Fallback error: {e2}")
                    print(f"Python is looking in: {sys.path}")
                    sys.exit(1)

            # 4. Initialize Tool
            print("  [Init] Droidrun imported successfully.")
            self.tools_instance = AdbTools(serial=self.serial)

            # 5. Test Connection
            # droidrun's async adb connection can be flaky on Windows if adb server is busy;
            # retry a few times before failing hard.
            state = None
            for attempt in range(3):
                try:
                    state = await self.tools_instance.get_state()
                    break
                except Exception as e:
                    print(f"  [Init] get_state attempt {attempt + 1} failed: {e}")
                    await asyncio.sleep(0.5)

            if state:
                print("  [Init] Droidrun connection established.")
            else:
                print("  [Init] Warning: Device connected but returned empty state (or retries exhausted).")

            # 6. Get Resolution
            self.device_width, self.device_height = await self._get_device_resolution()

        except Exception as e:
            print(f"Failed to initialize droidrun components: {e}")
            import traceback
            traceback.print_exc()
            raise

    # ------------------------------------------------------------------
    # STATE RETRIEVAL WITH ROBUSTNESS
    # ------------------------------------------------------------------
    async def _get_state_with_retry(self, max_retries: int = 3) -> Optional[Dict]:
        """Get UI state with retry logic."""
        await asyncio.sleep(self.delays["observation"])

        for attempt in range(max_retries):
            try:
                if not self.tools_instance:
                    await self.initialize_droidrun_components()

                state = await self.tools_instance.get_state()

                # Handle droidrun response format (4-tuple: description, xml, elements_list, context)
                if isinstance(state, tuple) and len(state) == 4:
                    description, xml_content, elements_list, context = state

                    # The elements_list is already parsed - use it directly
                    if elements_list and isinstance(elements_list, list):
                        # Convert droidrun format to our format
                        ui_elements = []
                        for elem in elements_list:
                            ui_elements.append({
                                "index": elem.get("index", len(ui_elements)),
                                "text": elem.get("text", ""),
                                "content_description": "",  # Not provided in this format
                                "class": elem.get("className", ""),
                                "clickable": True,  # Assume clickable since they're in the list
                                "scrollable": False,
                                "editable": False,
                                "bounds": elem.get("bounds", ""),
                                "visible": True
                            })

                        return {"ui_elements": ui_elements, "description": description, "context": context}

                    # Fallback to XML parsing
                    elif xml_content:
                        return self._parse_xml_to_state(xml_content)
                    else:
                        print("  [State] No usable content in droidrun state")
                        return {"blind_mode": True, "error": "No usable content"}

                elif isinstance(state, tuple):
                    print(f"  [State] Unexpected tuple length: {len(state)}")
                    return {"blind_mode": True, "error": f"Unexpected tuple format: {len(state)} items"}
                elif isinstance(state, dict):
                    # Already a dict, process it
                    if state:
                        return state
                elif state:
                    # Some other format, try to process
                    return {"raw_state": state}

                print(f"  [State] Attempt {attempt + 1}: Empty or invalid state returned")

            except Exception as e:
                print(f"  [State] Attempt {attempt + 1} failed: {e}")

            if attempt < max_retries - 1:
                await asyncio.sleep(1)

        print("  [State] All attempts failed - returning blind mode")
        return {"blind_mode": True, "error": "Failed to get UI state"}

    def _parse_xml_to_state(self, xml_content: str) -> Optional[Dict]:
        """Parse XML UI dump to structured state."""
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml_content)

            nodes = []
            for i, node in enumerate(root.iter()):
                attrs = node.attrib

                # Extract basic properties
                is_clickable = attrs.get('clickable', 'false').lower() == 'true'
                is_scrollable = attrs.get('scrollable', 'false').lower() == 'true'
                is_editable = attrs.get('password', 'false').lower() == 'true' or 'edit' in attrs.get('class', '').lower()

                # Only include interactive elements
                if is_clickable or is_scrollable or is_editable:
                    node_data = {
                        "index": len(nodes),
                        "text": attrs.get('text', ''),
                        "content_description": attrs.get('content-desc', ''),
                        "class": attrs.get('class', ''),
                        "clickable": is_clickable,
                        "scrollable": is_scrollable,
                        "editable": is_editable,
                        "bounds": attrs.get('bounds', ''),
                        "visible": attrs.get('visible', 'true').lower() == 'true'
                    }
                    nodes.append(node_data)

            return {"ui_elements": nodes, "xml_content": xml_content}

        except Exception as e:
            print(f"XML parsing failed: {e}")
            return None

    def _extract_ui_elements(self, state: Dict) -> List[Dict]:
        """Extract UI elements with consistent keys and high precision coordinates."""
        if state.get("blind_mode"): return []
        elements = state.get("ui_elements", [])

        simplified = []
        for elem in elements[:80]:
            # Combine all possible identifiers into one 'label'
            text = (elem.get("text") or "").strip()
            desc = (elem.get("content_description") or "").strip()
            label = f"{text} {desc}".strip() or "Unnamed Element"
            
            # Initialize default percentage coordinates
            cx, cy = 50.0, 50.0
            
            # Physical center calculation
            bounds = elem.get("bounds", "")
            coords = re.findall(r'\d+', bounds)
            
            if len(coords) == 4:
                # Calculate actual pixel center
                px_x = (int(coords[0]) + int(coords[2])) // 2
                px_y = (int(coords[1]) + int(coords[3])) // 2
                
                # Convert to high-precision 0.1% scale (0.0 to 100.0)
                cx = round((px_x / self.device_width) * 1000) / 10.0
                cy = round((px_y / self.device_height) * 1000) / 10.0

            simplified.append({
                "index": elem["index"],
                "label": label[:40], 
                "pos": f"({cx}%, {cy}%)", # Now cx and cy are always defined
                "clickable": elem.get("clickable", False),
                "editable": elem.get("editable", False)
            })
        return simplified

    # ------------------------------------------------------------------
    # REACT LOOP IMPLEMENTATION
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # REPLACE YOUR run_react_loop WITH THIS
    # ------------------------------------------------------------------
    async def run_react_loop(self, goal: str, max_steps: int = 30) -> Dict[str, Any]:
        self.current_goal = goal
        self.max_steps = max_steps
        self.step_count = 0

        print(f"\n=== CUSTOM ReAct Loop Started ===")
        print(f"Goal: {goal}")

        previous_feedback = ""
        # We only use this structured list. 'action_history_str' is removed.
        history_log = [] 

        try:
            await self.initialize_droidrun_components()

            for step in range(max_steps):
                self.step_count = step + 1
                print(f"\n--- [STEP {self.step_count}/{max_steps}] ---")
                await self._wait_for_ui_stability()
                # 1. OBSERVE
                print("  [Observe] Getting UI state...")
                current_state = await self._get_state_with_retry()
                if not current_state:
                    return {"success": False, "error": "Could not observe UI state"}

                ui_elements = self._extract_ui_elements(current_state)
                self._track_screen_state_for_stuck_detection(ui_elements)

                # Generate History String for LLMs
                history_str = ""
                if not history_log:
                    history_str = "Start of task."
                else:
                    for h in history_log[-5:]: 
                        status_label = "SUCCESS" if h['success'] else "FAILED"
                        history_str += f"- Step {h['step']}: {h['thought']} (Action: {h['action']} -> {status_label})\n"
                # 1.5 KEYBOARD AWARENESS (UPGRADED)
                print("  [Observe] Checking physical keyboard status...")
                # Call the ADB-based check instead of just looking at UI elements
                if await self._is_keyboard_visible():
                    keyboard_hint = (
                        "\n[SYSTEM NOTE]: The physical keyboard is OPEN and covering the bottom "
                        "half of the screen. If you cannot see the element you need, use "
                        "'hide_keyboard' or 'press_enter' to dismiss it."
                    )
                    previous_feedback += keyboard_hint
                else:
                    # Optional: Heuristic fallback if ADB fails
                    if any(e.get("editable") for e in ui_elements):
                         print("  [Observe] Keyboard likely up based on focus.")
                # =========================================================
                # VERIFICATION: Only check after actions have been taken
                # =========================================================
                # Skip verification on step 1 (before any actions)
                if self.step_count > 1:
                    print("  [Verifier] Checking if goal is done...")
                    # We ask the "Strict Judge" LLM if the goal is actually done
                    is_done = await self._check_goal_status_with_llm(ui_elements, goal, history_str)

                    if is_done:
                        print(f"  [SUCCESS] LLM Verifier confirmed goal achieved!")
                        return {"success": True, "steps_taken": self.step_count, "goal": goal}
                # =========================================================

                # 2. REASON
                print("  [Reason] Consulting LLM...")
                action = await self._ask_llm_for_action(
                    goal, ui_elements, feedback=previous_feedback, history=history_str
                )

                if not action:
                    return {"success": False, "error": "LLM reasoning failed"}

                # Safety: If Actor says DONE but Verifier said NO above, force continue
                if action.get("action") == "DONE":
                    print("  [Verifier] Agent claimed DONE, but visual proof is missing. Forcing continuation.")
                    previous_feedback = "You claimed 'DONE', but the screen does not show the goal is completed yet (e.g., call is not active). Continue."
                    continue

                print(f"  [Reason] Action: {action.get('action')} - {action.get('thought_process', '')}")

                # Stuck Detection & Action Execution (Keep your existing logic here)
                action = self._detect_and_fix_stuck_patterns(action, ui_elements)
                print("  [Act] Executing action...")
                success = await self._execute_action(action)

                if action.get("action") == "long_press":
                    print("  [Verifier] Waiting for popup animation...")
                    await asyncio.sleep(1.2)

                # Update Structured History
                history_log.append({
                    "step": step + 1,
                    "action": action.get("action"),
                    "thought": action.get("status", action.get("thought_process", "Processing...")), 
                    "success": success
                })

                if success:
                    previous_feedback = ""
                else:
                    print("  [Reflexion] Action failed.")
                    previous_feedback = f"CRITICAL ERROR: Last action '{action.get('action')}' failed. Do not repeat it."

                self._track_action_for_stuck_detection(action)
                
                # Small technical wait before next loop
                await asyncio.sleep(0.5) 

            return {"success": False, "error": "Max steps exceeded"}

        except Exception as e:
            print(f"ReAct loop error: {e}")
            return {"success": False, "error": str(e)}

    async def _check_goal_status_with_llm(self, ui_elements: List[Dict], goal: str, history: str) -> bool:
        """Ask LLM if the goal is achieved based on visual evidence."""
        if not self.llm_client:
            return False

        try:
            # 1. Construct UI Description
            ui_description = "VISIBLE SCREEN TEXT:\n"
            for elem in ui_elements:
    # Use the 'label' key you created in _extract_ui_elements
                content = elem.get('label', "")
                if content:
                    ui_description += f"- {content}\n"

            # 2. Construct Prompt with Explicit Warning
            user_prompt = (
                f"USER GOAL: {goal}\n\n"
                f"LAST 5 ACTIONS:\n{history}\n\n"
                f"VISIBLE SCREEN ELEMENTS:\n{ui_description}\n"
                f"----------------\n"
                f"VERIFICATION TASK:\n"
                f"You are a judge verifying if the action was successful.\n"
                f"If the goal involved a 'long_press', look for evidence of a popup or context menu.\n\n"
                f"SUCCESS INDICATORS FOR LONG_PRESS:\n"
                f"- New small buttons appearing near the target (e.g., 'Copy', 'Share', 'App Info').\n"
                f"- Reaction bubbles appearing over a message.\n"
                f"- A change in the top header bar (e.g., showing '1 selected').\n\n"
                f"STRICT JUDGMENT: Does the CURRENT SCREEN show proof that the goal is ACHIEVED?\n"
                f"FINAL DECISION: Respond ONLY with JSON: {{\"achieved\": true/false, \"reason\": \"why yes/no\"}}"
            )

            # 3. Call LLM
            response = await self.llm_client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "system", "content": "You are a judge. Output JSON only."},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=150
            )

            # 4. Parse Result
            content = response.choices[0].message.content.strip()
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            data = json.loads(content)

            # Debug print to see why it passed/failed
            reason = data.get('reason', 'No reason provided')
            print(f"  [Verifier] LLM Judge: {reason}")

            return data.get("achieved", False)

        except Exception as e:
            print(f"  [Verifier] Error checking status: {e}")
            return False

    def _fallback_action(self, goal: str, ui_elements: List[Dict]) -> Dict[str, Any]:
        """Robust keyword-based fallback to recover from LLM failures."""
        goal_words = set(re.findall(r'\w+', goal.lower()))
        # Filter out common stop words
        stop_words = {'open', 'the', 'and', 'find', 'app', 'to', 'on', 'click', 'tap'}
        keywords = {w for w in goal_words if w not in stop_words and len(w) > 2}

        print(f"  [Fallback] LLM failed. Searching UI for keywords: {keywords}")

        # Attempt 1: Direct Keyword Match in Labels
        for elem in ui_elements:
            label = elem.get("label", "").lower()
            if any(key in label for key in keywords):
                print(f"  [Fallback] Found keyword match: '{label}' at index {elem['index']}")
                return {
                    "action": "tap_by_index",
                    "index": elem["index"],
                    "thought_process": f"Fallback: Tapping '{label}' because it matches goal keywords."
                }

        # Attempt 2: Progressive Interaction (Swipe down to find more)
        self.fallback_counter += 1
        if self.fallback_counter % 3 != 0:
            print("  [Fallback] No match found. Swiping to discover more elements.")
            return {
                "action": "swipe", "start_x": 50, "start_y": 70, "end_x": 50, "end_y": 30,
                "thought_process": "Fallback: Target not visible, scrolling down."
            }

        # Attempt 3: Last Resort (Reset to Home)
        print("  [Fallback] Stuck. Resetting to Home.")
        return {
            "action": "home",
            "thought_process": "Fallback: Recovery failed, resetting to home screen."
        }

    async def _ask_llm_for_action(self, goal: str, ui_elements: List[Dict], feedback: str = "", history: str = "") -> Optional[Dict]:
        """Ask LLM for one immediate action with a robust safety trigger for fallbacks."""
        if not self.llm_client:
            return self._fallback_action(goal, ui_elements)

        try:
            # 1. Build the UI description (ensure keys match extraction: 'label' and 'pos')
            ui_description = "VISIBLE SCREEN LAYOUT:\n"
            for elem in ui_elements:
                idx = f"[{elem['index']}]"
                pos = elem.get('pos', "(?,?)")
                label = elem.get('label', '{No Text}')
                ui_description += f"Index:[{elem['index']}] Label:\"{elem['label']}\" Pos:{elem['pos']}\n"

            user_prompt = f"CURRENT GOAL: {goal}\n\nACTION HISTORY:\n{history}\n\n{ui_description}"
            user_prompt += "\nIMPORTANT: In your JSON response, you MUST include the 'label' of the element you are tapping so I can verify its position."

            if feedback:
                user_prompt += f"\n\n[SYSTEM NOTE/WARNING]:\n{feedback}"

            # 2. Call LLM with strict temperature for reliability
            response = await self.llm_client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "system", "content": REACT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0, # Forces deterministic, rule-following output
                max_tokens=250
            )

            content = response.choices[0].message.content.strip()
            
            # Clean up potential markdown formatting if model hallucinates it
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "").strip()

            # 3. Parse and Normalize
            try:
                action_data = json.loads(content)
                
                # Check for stopping criteria immediately
                if action_data.get("action") == "DONE": 
                    return {"action": "DONE"}
                
                # Send to normalizer to catch off-schema actions (swipe_up, tap_text, etc)
                return self._normalize_llm_action(action_data, ui_elements)
            
            except json.JSONDecodeError as e:
                print(f"  [Error] LLM returned invalid JSON: {e}")
                # TRIGGER FALLBACK: Model failed to format correctly
                return self._fallback_action(goal, ui_elements)

        except Exception as e:
            print(f"  [Critical Error] LLM API Call failed: {e}")
            # TRIGGER FALLBACK: Network issue or API error
            return self._fallback_action(goal, ui_elements)

    def _normalize_llm_action(self, action: Dict[str, Any], ui_elements: List[Dict]) -> Dict[str, Any]:
        """
        Final Combined Normalizer:
        1. Checks for allowed schema actions.
        2. Normalizes directional swipe hallucinations (swipe_up, etc).
        3. Maps text-based taps to literal visual center indices.
        """
        at = (action.get("action") or "").strip()

        # Step 1: Strict Schema Pass
        allowed = {
            "tap_by_index", "tap_coordinates", "input_text", "swipe",
            "wait", "app_switch", "back", "home", "press_enter", 
            "DONE", "long_press", "double_tap"
        }
        if at in allowed:
            return action

        # Step 2: Normalize Directional Swipe Hallucinations
        # Clamped to the "Safe Zone" (15% to 85% of screen)
        if at in {"swipe_up", "scroll_up"}:
            return {"action": "swipe", "start_x": 50, "start_y": 70, "end_x": 50, "end_y": 30,
                    "thought_process": "Normalized swipe_up to Safe Zone swipe."}
        
        if at in {"swipe_down", "scroll_down"}:
            return {"action": "swipe", "start_x": 50, "start_y": 30, "end_x": 50, "end_y": 70,
                    "thought_process": "Normalized swipe_down to Safe Zone swipe."}
        
        if at in {"swipe_left"}:
            return {"action": "swipe", "start_x": 80, "start_y": 50, "end_x": 20, "end_y": 50,
                    "thought_process": "Normalized swipe_left."}
        
        if at in {"swipe_right"}:
            return {"action": "swipe", "start_x": 20, "start_y": 50, "end_x": 80, "end_y": 50,
                    "thought_process": "Normalized swipe_right."}

        # Step 3: Map Text/Desc Hallucinations to Visual Indices
        # Catches tap_by_text, tap_text, click_text, tap_by_desc
        if "tap" in at or "click" in at:
            target_query = (action.get("text") or action.get("desc") or "").strip().lower()
            if target_query:
                print(f"  [Normalize] Attempting to ground '{at}' for query: '{target_query}'")
                for elem in ui_elements:
                    elem_text = (elem.get("text") or "").lower()
                    elem_desc = (elem.get("desc") or "").lower()
                    
                    if target_query in elem_text or target_query in elem_desc:
                        print(f"  [Normalize] Successfully mapped to index {elem['index']}")
                        return {
                            "action": "tap_by_index",
                            "index": elem["index"],
                            "thought_process": f"Normalized {at} to tap_by_index based on text match."
                        }

        # Step 4: Final Safety Net
        # If the LLM sent something totally weird, force a 'back' or 'wait' to prevent crash
        print(f"  [Warning] Critical Hallucination: '{at}' is totally unknown. Forcing 'back'.")
        return {"action": "back", "thought_process": f"Emergency normalization for unsupported action '{at}'."}

    # ------------------------------------------------------------------
    # ACTION EXECUTION WITH DYNAMIC RE-GROUNDING
    # ------------------------------------------------------------------
    async def _execute_action(self, action: Dict[str, Any]) -> bool:
        """Fully synced execution logic for all defined Action Space capabilities."""
        try:
            action_type = action.get("action")

            # 1. Tapping Logic
            if action_type == "tap_by_index":
                success = await self._execute_tap_by_index_with_re_grounding(action)
                
                # If we just tapped a math operator, wait for the app to update
                label = action.get("label", "").lower()
                if any(op in label for op in ["+", "-", "=", "add", "plus"]):
                    print("  [Wait] Math operator detected. Settle delay...")
                    await asyncio.sleep(0.8) 
                return success

            elif action_type == "tap_coordinates":
                return await self._execute_tap_coordinates(action)
            
            elif action_type == "double_tap":
                target_index = action.get("index")
                # Rapidly tap twice
                await self.tools_instance.tap_by_index(target_index)
                await asyncio.sleep(0.1)
                result = await self.tools_instance.tap_by_index(target_index)
                return result is not None

            elif action_type == "long_press":
                target_index = action.get("index")
                print(f"  [Act] Precision Long-Pressing index {target_index}...")
                current_state = await self._get_state_with_retry()
                elements = current_state.get("ui_elements", [])
                
                if target_index < len(elements):
                    bounds = elements[target_index].get("bounds", "")
                    coords = re.findall(r'\d+', bounds)
                    if len(coords) == 4:
                        x = (int(coords[0]) + int(coords[2])) // 2
                        y = (int(coords[1]) + int(coords[3])) // 2
                        
                        # Use ASYNCIO here instead of os.system
                        cmd = f"adb -s {self.serial} shell input swipe {x} {y} {x} {y} 1500"
                        process = await asyncio.create_subprocess_shell(cmd)
                        await process.wait()
                        await asyncio.sleep(1.0)
                        return True
                return False

            # 2. Input Logic
            elif action_type == "input_text":
                return await self._execute_input_text(action)
            
            elif action_type == "press_enter":
                return await self.tools_instance.press_key(66)

            elif action_type == "hide_keyboard":
                # On Android, the back button usually dismisses the keyboard
                return await self.tools_instance.press_key(4)

            # 3. Movement & Navigation
            elif action_type == "swipe":
                return await self._execute_swipe(action)
            
            elif action_type == "fling":
                return await self._execute_swipe(action, duration=200)

            elif action_type == "wait":
                seconds = action.get("seconds", 2)
                await asyncio.sleep(seconds)
                return True

            elif action_type == "app_switch":
                return await self.tools_instance.press_key(187)

            elif action_type == "back":
                return await self._execute_back()
            
            elif action_type == "home":
                return await self._execute_home()

            else:
                print(f"  [Error] {action_type} is still missing execution logic.")
                return False

        except Exception as e:
            print(f"Action execution error: {e}")
            return False

    async def _execute_tap_by_index_with_re_grounding(self, action: Dict[str, Any]) -> bool:
        """Anchored Tapping: Finds the intended element by label even if the index shifted."""
        
        # 1. FETCH NEW STATE: Get fresh data immediately before the physical tap
        current_state = await self._get_state_with_retry() 
        if not current_state:
            print("  [Error] Failed to get fresh state for re-grounding.")
            return False

        elements = current_state.get("ui_elements", [])
        target_index = action.get("index", -1)
        
        # RECOMMENDATION: Clean the label once here to avoid matching empty strings
        intended_label = action.get("label", "").strip().lower() 
        
        target_element = None

        # 2. PRIORITY 1: Match by Label (The "Anchor")
        if intended_label:
            for elem in elements:
                # Combine text and desc from the FRESH state
                text = (elem.get('text') or "").lower()
                desc = (elem.get('content_description') or "").lower()
                current_label = f"{text} {desc}"
                
                if intended_label in current_label:
                    target_element = elem
                    print(f"  [Act] Anchor Found! '{intended_label}' re-grounded to NEW index {elem['index']}")
                    break

        # 3. PRIORITY 2: Fallback to literal Index
        if not target_element and 0 <= target_index < len(elements):
            target_element = elements[target_index]
            print(f"  [Act] No anchor match, falling back to literal index {target_index}")

        # 4. PERFORM PRECISION TAP
        # 4. PERFORM PRECISION TAP
        if target_element:
            bounds = target_element.get("bounds", "")
            coords = re.findall(r'\d+', bounds)
            if len(coords) == 4:
                # Recalculate center based on NEW coordinates from the fresh state
                x = (int(coords[0]) + int(coords[2])) // 2
                y = (int(coords[1]) + int(coords[3])) // 2
                
                self._save_debug_screenshot(x, y, f"tap_index_{target_element['index']}")

                # --- NEW RELIABLE TAP LOGIC STARTS HERE ---
                print(f"  [Act] Executing Reliable Tap (100ms hold) at Px:({x}, {y})")
                
                # A swipe on the same point for 100ms is more stable than a 'tap'
                cmd = f"adb -s {self.serial} shell input swipe {x} {y} {x} {y} 100"
                
                process = await asyncio.create_subprocess_shell(cmd)
                await process.wait()
                # --- NEW RELIABLE TAP LOGIC ENDS HERE ---
                
                return True

        print(f"  [Error] Could not find target element on screen during re-grounding.")
        return False
        

    def _find_best_text_match(self, ui_elements: List[Dict], original_action: Dict) -> Optional[Dict]:
        """Find best text match for re-grounding using 4-tier cascading fallback."""
        target_text = original_action.get("text", "").strip()
        target_desc = original_action.get("desc", "").strip()
        action_type = original_action.get("action", "")

        # Tier 1: Exact match (case-insensitive)
        for elem in ui_elements:
            elem_text = elem.get("text", "").strip()
            elem_desc = elem.get("content_description", "").strip()

            # Exact match on text or description
            if target_text and elem_text and target_text.lower() == elem_text.lower():
                return elem
            if target_desc and elem_desc and target_desc.lower() == elem_desc.lower():
                return elem

        # Tier 2: Substring match (contains target text)
        best_score = 0
        best_match = None

        for elem in ui_elements:
            elem_text = elem.get("text", "").lower()
            elem_desc = elem.get("content_description", "").lower()

            score = 0
            # Substring matching
            if target_text and target_text.lower() in elem_text:
                score += 3  # Higher weight for text match
            if target_desc and target_desc.lower() in elem_desc:
                score += 2  # Lower weight for desc match

            # Fuzzy similarity bonus
            if target_text and elem_text:
                similarity = difflib.SequenceMatcher(None, target_text.lower(), elem_text).ratio()
                if similarity > 0.8:
                    score += 2

            if score > best_score:
                best_score = score
                best_match = elem

        if best_match and best_score > 0:
            return best_match

        # Tier 3: Split keywords matching (for multi-word targets like "Accept Terms")
        if target_text and len(target_text.split()) > 1:
            keywords = [kw.lower().strip() for kw in target_text.split() if len(kw.strip()) > 1]
            if len(keywords) > 1:
                best_score = 0
                best_match = None

                for elem in ui_elements:
                    elem_text = elem.get("text", "").lower()
                    elem_desc = elem.get("content_description", "").lower()

                    # Count how many keywords are present
                    text_matches = sum(1 for kw in keywords if kw in elem_text)
                    desc_matches = sum(1 for kw in keywords if kw in elem_desc)

                    total_matches = text_matches + desc_matches
                    score = total_matches * 2  # 2 points per keyword match

                    # Bonus for consecutive keywords
                    elem_words = elem_text.split()
                    consecutive_bonus = 0
                    for i in range(len(keywords) - 1):
                        if keywords[i] in elem_text and keywords[i + 1] in elem_text:
                            consecutive_bonus += 1
                    score += consecutive_bonus

                    if score > best_score:
                        best_score = score
                        best_match = elem

                if best_match and best_score >= 2:  # Require at least 2 keyword matches
                    return best_match

        # Tier 4: Class heuristic (for input_text actions, find editable elements)
        if action_type == "input_text":
            for elem in ui_elements:
                if elem.get("editable") or "edit" in elem.get("class", "").lower():
                    return elem

        return None

    async def _execute_tap_coordinates(self, action: Dict[str, Any]) -> bool:
        """Execute tap at coordinates."""
        x_percent = action.get("x", 50)
        y_percent = action.get("y", 50)
        x, y = self.get_relative_coords(x_percent, y_percent)

        result = await self.tools_instance.tap_by_coordinates(x, y)
        print(f"  [Execute] tap_coordinates({x},{y}) -> {result}")
        return result is not None

    async def _execute_swipe(self, action: Dict[str, Any], duration: int = 500) -> bool:
        """Execute swipe within the 'Safe Zone' to avoid triggering system gestures."""
        # Force swipe to stay away from the very top/bottom/edges
        s_x = max(10, min(90, action.get("start_x", 50)))
        s_y = max(15, min(85, action.get("start_y", 70)))
        e_x = max(10, min(90, action.get("end_x", 50)))
        e_y = max(15, min(85, action.get("end_y", 20)))

        start_px_x, start_px_y = self.get_relative_coords(s_x, s_y)
        end_px_x, end_px_y = self.get_relative_coords(e_x, e_y)

        print(f"  [Act] Safe Swipe: ({s_x}%, {s_y}%) -> ({e_x}%, {e_y}%)")
        cmd = f"adb -s {self.serial} shell input swipe {start_px_x} {start_px_y} {end_px_x} {end_px_y} {duration}"
        process = await asyncio.create_subprocess_shell(cmd)
        await process.wait()
        
        # ESSENTIAL: Wait for the scroll animation to finish before the next "Observe"
        await asyncio.sleep(self.delays["swipe_settle"])
        return process.returncode == 0

    async def _execute_input_text(self, action: Dict[str, Any]) -> bool:
        index = action.get("index", -1)
        text = action.get("text", "")
        
        if index != -1:
            await self.tools_instance.tap_by_index(index)
            await asyncio.sleep(0.6)

        # ASYNC Subprocesses for clearing text
        cmd_select = f"adb -s {self.serial} shell input keyevent --meta 4096 29" 
        cmd_delete = f"adb -s {self.serial} shell input keyevent 67"
        
        p1 = await asyncio.create_subprocess_shell(cmd_select)
        await p1.wait()
        p2 = await asyncio.create_subprocess_shell(cmd_delete)
        await p2.wait()
        
        result = await self.tools_instance.input_text(text) 
        return result is not None

    async def _execute_back(self) -> bool:
        """Execute back button."""
        result = await self.tools_instance.press_key(4)  # KEYCODE_BACK
        print(f"  [Execute] back() -> {result}")
        await asyncio.sleep(self.delays["observation"])
        return result is not None

    async def _execute_home(self) -> bool:
        """Execute home button."""
        result = await self.tools_instance.press_key(3)  # KEYCODE_HOME
        print(f"  [Execute] home() -> {result}")
        return result is not None
    
    async def _execute_drag_and_drop(self, action: Dict):
        x1, y1 = self.get_relative_coords(action['start_x'], action['start_y'])
        x2, y2 = self.get_relative_coords(action['end_x'], action['end_y'])
        # A long duration (1000ms+) triggers the 'drag' state in most apps
        result = await self.tools_instance.swipe(x1, y1, x2, y2, duration=1500)
        return result is not None

    # ------------------------------------------------------------------
    # STUCK DETECTION AND RECOVERY
    # ------------------------------------------------------------------
    def _detect_and_fix_stuck_patterns(self, action: Dict[str, Any], ui_elements: List[Dict]) -> Dict[str, Any]:
        """Detect stuck patterns and force corrective actions."""

        # Pattern 1: Three consecutive back actions -> force home
        if (len(self.last_actions) >= 3 and
            all(act.get('action') == 'back' for act in self.last_actions[-3:])):
            print("  [Stuck Detector] Detected [back, back, back] pattern - forcing home reset")
            return {
                "action": "home",
                "thought_process": "Stuck detector: Too many back actions, resetting to home screen"
            }

        # Pattern 2: Screen toggling (A -> B -> A -> B)
        if len(self.screen_states) >= 4:
            # Check if alternating between two screen states
            recent_states = self.screen_states[-4:]
            if (recent_states[0] == recent_states[2] and
                recent_states[1] == recent_states[3] and
                recent_states[0] != recent_states[1]):
                print("  [Stuck Detector] Detected screen toggling (A->B->A->B) - forcing back")
                return {
                    "action": "back",
                    "thought_process": "Stuck detector: Detected screen toggling, going back"
                }

        return action  # No stuck pattern detected, use original action

    def _track_action_for_stuck_detection(self, action: Dict[str, Any]):
        """Track executed actions for stuck pattern detection."""
        # Track last 3 actions
        self.last_actions.append(action)
        if len(self.last_actions) > 3:
            self.last_actions.pop(0)

    def _track_screen_state_for_stuck_detection(self, ui_elements: List[Dict]):
        """Track screen state for loop detection."""
        # Create a simple hash of the screen content
        screen_content = ""
        for elem in ui_elements[:10]:  # Sample first 10 elements
            screen_content += f"{elem.get('text', '')}|{elem.get('class', '')}|"

        screen_hash = hash(screen_content)

        # Track last 4 screen states for pattern detection
        self.screen_states.append(screen_hash)
        if len(self.screen_states) > 4:
            self.screen_states.pop(0)

    # ------------------------------------------------------------------
    # MAIN ENTRY POINT
    # ------------------------------------------------------------------
    async def run_task(self, goal: str) -> Dict[str, Any]:
        """Main entry point for running the ReAct agent."""
        return await self.run_react_loop(goal)

# ------------------------------------------------------------------
# HELPER: DEVICE SELECTION
# ------------------------------------------------------------------
def get_connected_devices() -> List[str]:
    """Runs 'adb devices' and returns a list of connected device serials."""
    try:
        result = subprocess.run(["adb", "devices"], capture_output=True, text=True)
        lines = result.stdout.strip().split("\n")[1:] # Skip header
        devices = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices
    except FileNotFoundError:
        print("CRITICAL: 'adb' command not found. Is Android SDK Platform-Tools in your PATH?")
        sys.exit(1)

def select_device_interactive() -> str:
    """Asks the user to select a device from the connected list."""
    devices = get_connected_devices()

    if not devices:
        print("No Android devices found via ADB. Please connect a device and enable USB Debugging.")
        sys.exit(1)

    print("\nConnected Android Devices:")
    for i, serial in enumerate(devices):
        print(f"[{i+1}] {serial}")

    if len(devices) == 1:
        # Auto-confirm for single device
        choice = input(f"\nOnly one device found ({devices[0]}). Use this? (Y/n): ").strip().lower()
        if choice in ['', 'y', 'yes']:
            return devices[0]
        else:
            print("Operation cancelled.")
            sys.exit(0)

    while True:
        try:
            choice = input(f"\nSelect device (1-{len(devices)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(devices):
                return devices[idx]
            else:
                print(f"Invalid choice. Please enter 1-{len(devices)}.")
        except ValueError:
            print("Invalid input. Please enter a number.")

# ------------------------------------------------------------------
# MAIN LOOP - REACT MOBILE AGENT
# ------------------------------------------------------------------
async def main():
    parser = argparse.ArgumentParser(description="ReAct Mobile Agent for Android automation")
    parser.add_argument('command', type=str, help='Goal for the agent')
    parser.add_argument('--serial', type=str, help='Device serial (optional, will prompt if not provided)')
    parser.add_argument('--max-steps', type=int, default=30, help='Maximum steps for ReAct loop')

    args = parser.parse_args()

    # 1. Device Selection
    if args.serial:
        selected_serial = args.serial
        print(f"Using provided device serial: {selected_serial}")
    else:
        selected_serial = select_device_interactive()
        print(f"Target locked: {selected_serial}")

    # 2. Initialize Agent
    agent = ReActMobileAgent(device_serial=selected_serial)

    try:
        # 3. Run ReAct loop
        print(f"Running ReAct agent with goal: '{args.command}'")

        result = await agent.run_task(args.command)

        if result["success"]:
            print("\n[SUCCESS] Goal achieved!")
            print(f"Steps taken: {result['steps_taken']}")
        else:
            print("\n[FAILED] Goal not achieved")
            print(f"Error: {result.get('error', 'Unknown error')}")
            print(f"Steps taken: {result.get('steps_taken', 0)}")

    except KeyboardInterrupt:
        print("\n[OPERATION CANCELLED] User interrupted")
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())