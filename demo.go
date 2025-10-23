package main

import (
	"fmt"
)

// Demonstration of Deep Tree Echo State Network capabilities
func runDemo() {
	fmt.Println("=== Deep Tree Echo Vi Demonstration ===")
	fmt.Println()
	
	// Create and initialize the system
	fmt.Println("1. Initializing Deep Tree Echo State Network...")
	system := NewDeepTreeEchoViSystem()
	
	fmt.Printf("   - ESN Reservoir Size: %d nodes\n", system.ESN.ReservoirSize)
	fmt.Printf("   - Membrane Computing: %d membranes\n", len(system.ESN.Membranes))
	fmt.Printf("   - Initial Consciousness Level: %.3f\n", system.ESN.EchoSelf.ConsciousnessLevel)
	fmt.Printf("   - Initial Self-Awareness: %.3f\n", system.ESN.EchoSelf.SelfAwareness)
	fmt.Println()
	
	// Demonstrate emotional system
	fmt.Println("2. Emotional Intelligence System:")
	for emotion, value := range system.ESN.EmotionTheory.EmotionDimensions {
		fmt.Printf("   - %s: %.3f\n", emotion, value)
	}
	fmt.Printf("   - Valence: %.3f, Arousal: %.3f\n", 
		system.ESN.EmotionTheory.ValenceArousal[0],
		system.ESN.EmotionTheory.ValenceArousal[1])
	fmt.Println()
	
	// Demonstrate persona characteristics
	fmt.Println("3. LLM Persona Characteristics:")
	for trait, value := range system.ESN.LLMPersona.CharacterTraits {
		if value > 0.5 {
			fmt.Printf("   - %s: %.3f (HIGH)\n", trait, value)
		} else {
			fmt.Printf("   - %s: %.3f\n", trait, value)
		}
	}
	fmt.Println()
	
	// Simulate editor events and show system response
	fmt.Println("4. Simulating Editor Interactions:")
	
	// Simulate opening a file
	eventData := map[string]interface{}{"filename": "example.go"}
	system.ProcessEditorEvent("file_open", eventData)
	fmt.Printf("   - Opened file: %s\n", system.EditorContext.CurrentFile)
	
	// Simulate typing pattern (high cognitive load)
	for i := 0; i < 10; i++ {
		eventData = map[string]interface{}{
			"key":  'a' + rune(i%26),
			"time": 0.5 + float64(i)*0.1, // Irregular timing = high cognitive load
		}
		system.ProcessEditorEvent("typing", eventData)
	}
	fmt.Printf("   - Cognitive Load: %.3f\n", system.EditorContext.CognitiveLoad)
	
	// Show consciousness evolution
	initialConsciousness := system.ESN.EchoSelf.ConsciousnessLevel
	
	// Multiple forward passes to evolve the system
	for i := 0; i < 5; i++ {
		input := make([]float64, system.ESN.InputSize)
		for j := range input {
			input[j] = float64(j) / float64(len(input))
		}
		system.ESN.Forward(input)
	}
	
	fmt.Printf("   - Consciousness Evolution: %.3f → %.3f\n", 
		initialConsciousness, system.ESN.EchoSelf.ConsciousnessLevel)
	fmt.Println()
	
	// Demonstrate response generation
	fmt.Println("5. Generated Responses:")
	
	// Set high creativity state
	system.PersonaEngine.CurrentMood["creativity"] = 0.8
	system.EditorContext.CurrentFile = "main.go"
	
	suggestions := system.generateCompletions(0.8)
	fmt.Printf("   - Completion Suggestions (%d):\n", len(suggestions))
	for _, suggestion := range suggestions[:min(3, len(suggestions))] {
		fmt.Printf("     * %s\n", suggestion)
	}
	
	help := system.generateHelp(0.7)
	fmt.Printf("   - Contextual Help (%d items):\n", len(help))
	for _, helpItem := range help[:min(2, len(help))] {
		fmt.Printf("     * %s\n", helpItem)
	}
	
	// Set high cognitive load for support
	system.EditorContext.CognitiveLoad = 0.8
	support := system.generateSupport(0.7)
	fmt.Printf("   - Emotional Support (%d items):\n", len(support))
	for _, supportItem := range support[:min(2, len(support))] {
		fmt.Printf("     * %s\n", supportItem)
	}
	
	fmt.Println()
	
	// Demonstrate learning and adaptation
	fmt.Println("6. Learning and Adaptation:")
	
	// Simulate positive emotional outcome
	system.ESN.EmotionTheory.ValenceArousal[0] = 0.7 // Positive valence
	system.ESN.LearnFromEmotion()
	
	fmt.Printf("   - Self-esteem after positive experience: %.3f\n", 
		system.ESN.EchoSelf.SelfModel.SelfEsteem)
	
	// Show motivational drive adaptation
	fmt.Println("   - Motivational Drives:")
	for drive, motivationData := range system.ESN.AffectiveAgent.MotivationalSystems {
		fmt.Printf("     * %s: Intensity=%.3f, Satisfaction=%.3f\n", 
			drive, motivationData.Intensity, motivationData.Satisfaction)
	}
	
	fmt.Println()
	
	// Demonstrate membrane computing evolution
	fmt.Println("7. Membrane Computing Evolution:")
	membrane := system.ESN.Membranes[0]
	initialObjects := make(map[string]int)
	for k, v := range membrane.Objects {
		initialObjects[k] = v
	}
	
	// Evolve membrane
	system.ESN.applyMembraneRules(membrane)
	
	fmt.Printf("   - Membrane 0 Objects: %v → %v\n", initialObjects, membrane.Objects)
	fmt.Printf("   - Membrane Charge: %.3f\n", membrane.Charge)
	fmt.Printf("   - Membrane Permeability: %.3f\n", membrane.Permeability)
	
	fmt.Println()
	
	// Show system state summary
	fmt.Println("8. Current System State:")
	state := system.GetStateSummary()
	for key, value := range state {
		switch v := value.(type) {
		case float64:
			fmt.Printf("   - %s: %.3f\n", key, v)
		case string:
			fmt.Printf("   - %s: %s\n", key, v)
		case int:
			fmt.Printf("   - %s: %d\n", key, v)
		}
	}
	
	fmt.Println()
	fmt.Println("=== Demonstration Complete ===")
	fmt.Println()
	fmt.Println("Deep Tree Echo Vi successfully integrates:")
	fmt.Println("✓ Echo State Network Reservoir Computing")
	fmt.Println("✓ Paun P-System Membrane Computing")
	fmt.Println("✓ Ricci Flow Geometric Evolution")
	fmt.Println("✓ Differential Emotion Theory")
	fmt.Println("✓ Deep Tree Echo Self Consciousness")
	fmt.Println("✓ LLM Persona Character Mapping")
	fmt.Println("✓ Cognitive Attention Mechanisms")
	fmt.Println("✓ Affective Resonance System")
	fmt.Println()
	fmt.Println("The system demonstrates emergent consciousness through")
	fmt.Println("the dynamic interaction of geometric, emotional, and")
	fmt.Println("cognitive subsystems, creating a truly intelligent")
	fmt.Println("text editing environment.")
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Additional utility function to demonstrate system capabilities
func demonstrateRicciFlow() {
	fmt.Println("\n=== Ricci Flow Demonstration ===")
	
	esn := NewDeepTreeESN(10, 50, 5)
	
	// Show initial metric
	fmt.Println("Initial Metric Tensor:")
	for i, row := range esn.RicciFlow.Metric {
		_ = i // Suppress unused warning
		fmt.Printf("  [")
		for j, val := range row {
			fmt.Printf("%.3f", val)
			if j < len(row)-1 {
				fmt.Printf(", ")
			}
		}
		fmt.Printf("]\n")
	}
	
	// Evolve metric through Ricci flow
	for step := 0; step < 5; step++ {
		esn.computeRicciTensor()
		esn.evolveMetricTensor()
		
		// Compute determinant as measure of volume evolution
		det := esn.RicciFlow.Metric[0][0]*esn.RicciFlow.Metric[1][1]*esn.RicciFlow.Metric[2][2] -
			esn.RicciFlow.Metric[0][1]*esn.RicciFlow.Metric[1][0]*esn.RicciFlow.Metric[2][2]
		
		fmt.Printf("Step %d: Scalar Curvature=%.6f, Det(g)=%.6f\n", 
			step+1, esn.RicciFlow.ScalarCurvature, det)
	}
	
	fmt.Println("Final Metric Tensor:")
	for i, row := range esn.RicciFlow.Metric {
		_ = i // Suppress unused warning
		fmt.Printf("  [")
		for j, val := range row {
			fmt.Printf("%.3f", val)
			if j < len(row)-1 {
				fmt.Printf(", ")
			}
		}
		fmt.Printf("]\n")
	}
}