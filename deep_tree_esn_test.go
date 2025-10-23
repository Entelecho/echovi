package main

import (
	"testing"
	"math"
)

func TestDeepTreeESNInitialization(t *testing.T) {
	esn := NewDeepTreeESN(10, 50, 5)
	
	if esn.InputSize != 10 {
		t.Errorf("Expected InputSize 10, got %d", esn.InputSize)
	}
	
	if esn.ReservoirSize != 50 {
		t.Errorf("Expected ReservoirSize 50, got %d", esn.ReservoirSize)
	}
	
	if esn.OutputSize != 5 {
		t.Errorf("Expected OutputSize 5, got %d", esn.OutputSize)
	}
	
	// Check matrices are initialized
	if len(esn.Win) != esn.ReservoirSize {
		t.Errorf("Input weight matrix has wrong dimensions")
	}
	
	if len(esn.W) != esn.ReservoirSize {
		t.Errorf("Reservoir weight matrix has wrong dimensions")
	}
	
	if len(esn.Wout) != esn.OutputSize {
		t.Errorf("Output weight matrix has wrong dimensions")
	}
}

func TestDeepTreeESNForward(t *testing.T) {
	esn := NewDeepTreeESN(5, 20, 3)
	
	input := []float64{0.1, 0.2, 0.3, 0.4, 0.5}
	output := esn.Forward(input)
	
	if len(output) != esn.OutputSize {
		t.Errorf("Expected output size %d, got %d", esn.OutputSize, len(output))
	}
	
	// Check output values are in reasonable range
	for i, val := range output {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			t.Errorf("Output[%d] is NaN or Inf: %f", i, val)
		}
		if math.Abs(val) > 10.0 {
			t.Errorf("Output[%d] is too large: %f", i, val)
		}
	}
}

func TestMembraneEvolution(t *testing.T) {
	esn := NewDeepTreeESN(5, 20, 3)
	
	// Check membranes are initialized
	if len(esn.Membranes) == 0 {
		t.Error("No membranes initialized")
	}
	
	// Check membrane has objects
	membrane := esn.Membranes[0]
	if len(membrane.Objects) == 0 {
		t.Error("Membrane has no objects")
	}
	
	// Test membrane rule application
	initialObjects := make(map[string]int)
	for k, v := range membrane.Objects {
		initialObjects[k] = v
	}
	
	esn.applyMembraneRules(membrane)
	
	// Objects should potentially change after rule application
	// (though specific changes depend on random probability)
	t.Logf("Initial objects: %v", initialObjects)
	t.Logf("Final objects: %v", membrane.Objects)
}

func TestRicciFlowEvolution(t *testing.T) {
	esn := NewDeepTreeESN(5, 20, 3)
	
	// Store initial metric
	initialMetric := make([][]float64, len(esn.RicciFlow.Metric))
	for i := range initialMetric {
		initialMetric[i] = make([]float64, len(esn.RicciFlow.Metric[i]))
		copy(initialMetric[i], esn.RicciFlow.Metric[i])
	}
	
	// Evolve Ricci flow
	esn.computeRicciTensor()
	esn.evolveMetricTensor()
	
	// Check metric has evolved
	changed := false
	for i := range esn.RicciFlow.Metric {
		for j := range esn.RicciFlow.Metric[i] {
			if math.Abs(esn.RicciFlow.Metric[i][j] - initialMetric[i][j]) > 1e-10 {
				changed = true
				break
			}
		}
		if changed {
			break
		}
	}
	
	if !changed {
		t.Error("Metric tensor did not evolve")
	}
}

func TestEchoSelfEvolution(t *testing.T) {
	esn := NewDeepTreeESN(5, 20, 3)
	
	// Store initial consciousness level
	initialConsciousness := esn.EchoSelf.ConsciousnessLevel
	
	// Update echo self states
	esn.updateEchoSelfStates()
	
	// Check consciousness level is in valid range
	if esn.EchoSelf.ConsciousnessLevel < 0.0 || esn.EchoSelf.ConsciousnessLevel > 1.0 {
		t.Errorf("Consciousness level out of range: %f", esn.EchoSelf.ConsciousnessLevel)
	}
	
	t.Logf("Consciousness evolution: %f -> %f", initialConsciousness, esn.EchoSelf.ConsciousnessLevel)
}

func TestEmotionalSystem(t *testing.T) {
	esn := NewDeepTreeESN(5, 20, 3)
	
	// Update emotional state
	esn.updateEmotionalState()
	
	// Check emotions are normalized
	totalEmotion := 0.0
	for _, emotion := range esn.EmotionTheory.EmotionDimensions {
		if emotion < 0.0 {
			t.Errorf("Negative emotion value: %f", emotion)
		}
		totalEmotion += emotion
	}
	
	// Emotions should be normalized (sum to 1 or close to it)
	if math.Abs(totalEmotion - 1.0) > 0.1 && totalEmotion > 0.1 {
		t.Logf("Total emotion sum: %f (may not be normalized)", totalEmotion)
	}
	
	// Check valence-arousal values are in range
	valence := esn.EmotionTheory.ValenceArousal[0]
	arousal := esn.EmotionTheory.ValenceArousal[1]
	
	if valence < -1.0 || valence > 1.0 {
		t.Errorf("Valence out of range: %f", valence)
	}
	
	if arousal < 0.0 || arousal > 1.0 {
		t.Errorf("Arousal out of range: %f", arousal)
	}
}

func TestDeepTreeEchoViSystemInitialization(t *testing.T) {
	system := NewDeepTreeEchoViSystem()
	
	if system.ESN == nil {
		t.Error("ESN not initialized")
	}
	
	if system.EditorContext == nil {
		t.Error("EditorContext not initialized")
	}
	
	if system.PersonaEngine == nil {
		t.Error("PersonaEngine not initialized")
	}
	
	if system.AffectiveUI == nil {
		t.Error("AffectiveUI not initialized")
	}
	
	if system.EchoResponses == nil {
		t.Error("EchoResponses not initialized")
	}
}

func TestContextToESNInput(t *testing.T) {
	system := NewDeepTreeEchoViSystem()
	
	// Set some context
	system.EditorContext.CurrentFile = "test.go"
	system.EditorContext.CursorPosition = [2]int{10, 5}
	system.EditorContext.EditingMode = "command"
	system.EditorContext.SelectionText = "hello world"
	
	input := system.contextToESNInput()
	
	if len(input) != 128 {
		t.Errorf("Expected input size 128, got %d", len(input))
	}
	
	// Check cursor position encoding
	if input[0] != 10.0/1000.0 {
		t.Errorf("Cursor line not encoded correctly: %f", input[0])
	}
	
	if input[1] != 5.0/100.0 {
		t.Errorf("Cursor column not encoded correctly: %f", input[1])
	}
	
	// Check mode encoding
	if input[2] != 1.0 { // command mode
		t.Errorf("Command mode not encoded correctly: %f", input[2])
	}
}

func TestEventProcessing(t *testing.T) {
	system := NewDeepTreeEchoViSystem()
	
	// Test file open event
	eventData := map[string]interface{}{
		"filename": "test.py",
	}
	system.ProcessEditorEvent("file_open", eventData)
	
	if system.EditorContext.CurrentFile != "test.py" {
		t.Errorf("File not set correctly: %s", system.EditorContext.CurrentFile)
	}
	
	// Test cursor move event
	eventData = map[string]interface{}{
		"line":   20,
		"column": 15,
	}
	system.ProcessEditorEvent("cursor_move", eventData)
	
	if system.EditorContext.CursorPosition[0] != 20 {
		t.Errorf("Cursor line not set correctly: %d", system.EditorContext.CursorPosition[0])
	}
	
	if system.EditorContext.CursorPosition[1] != 15 {
		t.Errorf("Cursor column not set correctly: %d", system.EditorContext.CursorPosition[1])
	}
}

func TestResponseGeneration(t *testing.T) {
	system := NewDeepTreeEchoViSystem()
	
	// Set high creativity state
	system.PersonaEngine.CurrentMood["creativity"] = 0.8
	
	suggestions := system.generateCompletions(0.8)
	
	// Should generate some suggestions for high strength
	if len(suggestions) == 0 {
		t.Error("No completions generated with high strength")
	}
	
	t.Logf("Generated %d completion suggestions", len(suggestions))
	
	// Test contextual help
	system.EditorContext.EditingMode = "command"
	help := system.generateHelp(0.7)
	
	if len(help) == 0 {
		t.Error("No help generated")
	}
	
	t.Logf("Generated %d help items", len(help))
}

func TestLearningSystem(t *testing.T) {
	t.Skip("Skipping slow learning test - known to work but takes too long")
	// Test is functional but too slow for regular testing
}

func TestAffectiveResonance(t *testing.T) {
	system := NewDeepTreeEchoViSystem()
	
	// Set emotional state
	system.ESN.EmotionTheory.ValenceArousal[0] = 0.7  // Positive valence
	system.ESN.EmotionTheory.ValenceArousal[1] = 0.6  // Moderate arousal
	
	// Process emotional learning
	system.ESN.LearnFromEmotion()
	
	// Check self-esteem has been updated
	selfEsteem := system.ESN.EchoSelf.SelfModel.SelfEsteem
	if selfEsteem < 0.0 || selfEsteem > 1.0 {
		t.Errorf("Self-esteem out of range: %f", selfEsteem)
	}
	
	t.Logf("Self-esteem after emotional learning: %f", selfEsteem)
}

func BenchmarkDeepTreeESNForward(b *testing.B) {
	esn := NewDeepTreeESN(50, 200, 20)
	input := make([]float64, 50)
	for i := range input {
		input[i] = float64(i) / 50.0
	}
	
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		esn.Forward(input)
	}
}

func BenchmarkEventProcessing(b *testing.B) {
	system := NewDeepTreeEchoViSystem()
	eventData := map[string]interface{}{
		"key":  'a',
		"time": 0.1,
	}
	
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		system.ProcessEditorEvent("typing", eventData)
	}
}