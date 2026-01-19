# ReAct Mobile Agent for Android Automation

An intelligent Android automation agent that uses Large Language Models (LLMs) to perform tasks on Android devices through natural language commands. Built on the ReAct (Reasoning + Acting) framework, this agent observes the device screen, reasons about the next action, executes it, and verifies the results.

## Features

- 🤖 **LLM-Powered Automation**: Uses OpenAI's GPT models to understand and execute natural language tasks
- 📱 **Android Device Control**: Full control over Android devices via ADB
- 🎯 **Precision Actions**: High-precision tapping with element re-grounding for reliable interactions
- 🔄 **Stuck Detection**: Automatically detects and recovers from loops and stuck states
- ⌨️ **Keyboard Awareness**: Detects and handles keyboard visibility issues
- 📊 **Action History Tracking**: Maintains context of previous actions for better decision-making
- 🛡️ **Error Recovery**: Robust fallback mechanisms when LLM fails or returns invalid actions

## Prerequisites

- **Python 3.8+**
- **Android Debug Bridge (ADB)** installed and in your PATH
- **Android Device** connected via USB with USB Debugging enabled
- **OpenAI API Key** (set as environment variable)
- **Droidrun** library (included in the repository)

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies**:
   ```bash
   pip install openai asyncio
   ```

3. **Set up your OpenAI API key**:
   
   **Windows (PowerShell)**:
   ```powershell
   $env:OPENAI_API_KEY="your-api-key-here"
   ```
   
   **Windows (CMD)**:
   ```cmd
   set OPENAI_API_KEY=your-api-key-here
   ```
   
   **Linux/Mac**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

4. **Ensure ADB is accessible**:
   - Download [Android Platform Tools](https://developer.android.com/studio/releases/platform-tools)
   - Add to your system PATH, or use the included `platform-tools` folder
   - Verify with: `adb devices`

5. **Connect your Android device**:
   - Enable Developer Options on your Android device
   - Enable USB Debugging
   - Connect via USB and authorize the computer

## Usage

### Basic Usage

```bash
python agent2.py "your task description here"
```

### Examples

**Open an app**:
```bash
python agent2.py "Open WhatsApp"
```

**Navigate and interact**:
```bash
python agent2.py "Open Settings and turn on Wi-Fi"
```

**Send a message**:
```bash
python agent2.py "Open WhatsApp, find John, and send him 'Hello, how are you?'"
```

**With device serial** (skip device selection):
```bash
python agent2.py "Open Calculator" --serial YOUR_DEVICE_SERIAL
```

**With custom max steps**:
```bash
python agent2.py "Navigate to Contacts" --max-steps 50
```

### Command Line Arguments

- `command` (required): The natural language goal/task for the agent
- `--serial` (optional): Device serial number (if not provided, you'll be prompted)
- `--max-steps` (optional): Maximum steps for the ReAct loop (default: 30)

## How It Works

The agent follows a **ReAct loop** (Reason + Act):

1. **Observe**: Captures the current UI state from the Android device
2. **Reason**: Consults the LLM to determine the next action based on the goal and current state
3. **Act**: Executes the action (tap, swipe, input text, etc.)
4. **Verify**: Checks if the goal has been achieved

### Supported Actions

- `tap_by_index`: Tap an element by its index (with label for re-grounding)
- `tap_coordinates`: Tap at specific screen coordinates (0-100%)
- `input_text`: Enter text into a text field
- `swipe`: Scroll/swipe in any direction
- `long_press`: Long press on an element
- `double_tap`: Double tap on an element
- `back`: Press the back button
- `home`: Press the home button
- `app_switch`: Switch between apps
- `press_enter`: Press Enter key
- `wait`: Wait for a specified duration

### Key Features Explained

**Precision Tapping**: The agent calculates the exact center point of UI elements and uses direct ADB commands for reliable tapping, even if elements move between steps.

**Stuck Detection**: Automatically detects:
- Repeated back actions (3+ times)
- Screen toggle loops (A→B→A→B pattern)
- Unchanged screen states (3 consecutive identical screens)

**Keyboard Awareness**: Detects when the keyboard is open and provides guidance to the LLM to dismiss it before interacting with bottom UI elements.

**Action Re-grounding**: Uses element labels to find targets even if their indices change, making the agent more robust to UI changes.

## Project Structure

```
.
├── agent2.py          # Main ReAct agent implementation
└── README.md          # This file
```

## Troubleshooting

### "ADB command not found"
- Ensure Android Platform Tools is installed and in your PATH
- Or use the included `platform-tools` folder

### "OPENAI_API_KEY not set"
- Set the environment variable before running the script
- The script will warn but continue with fallback heuristics (limited functionality)

### "No Android devices found"
- Check USB connection
- Enable USB Debugging on your device
- Authorize the computer when prompted on device
- Run `adb devices` to verify connection

### Agent gets stuck
- The agent has built-in stuck detection, but if it persists:
  - Increase `--max-steps` to allow more attempts
  - Check if the task is achievable on the current screen
  - Verify the device is responsive

### LLM returns invalid actions
- The agent normalizes common hallucinations (swipe_up → swipe, etc.)
- Falls back to keyword-based matching if LLM fails
- Check your OpenAI API key and quota

## Limitations

- Requires an active internet connection for LLM API calls
- Performance depends on LLM response time
- Some complex tasks may require multiple attempts
- Works best with standard Android UI patterns

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## License

This project uses the Droidrun library. Please refer to the respective licenses for more information.

## Acknowledgments

- Built using [Droidrun](https://github.com/D-roid/droidrun) for Android device interaction
- Uses OpenAI's API for LLM capabilities
- Inspired by the ReAct (Reasoning + Acting) framework

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify your setup meets all prerequisites
3. Check that your Android device is properly connected and authorized

---

**Note**: This agent uses AI to control your device. Always review actions before execution in production environments. Use responsibly.
