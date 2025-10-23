package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// Train the Deep Tree ESN using ridge regression with gradient descent
func (esn *DeepTreeESN) Train(inputs [][]float64, targets [][]float64) error {
	esn.mutex.Lock()
	defer esn.mutex.Unlock()
	
	if len(inputs) != len(targets) {
		return fmt.Errorf("inputs and targets must have the same length")
	}
	
	// Collect reservoir states for all training samples
	states := make([][]float64, len(inputs))
	
	// Reset reservoir state
	esn.resetState()
	
	// Forward pass through all training data
	for i, input := range inputs {
		output := esn.Forward(input)
		_ = output // We collect states, not outputs during training
		
		// Store reservoir state
		states[i] = make([]float64, esn.ReservoirSize)
		copy(states[i], esn.X)
	}
	
	// Solve for output weights using ridge regression
	err := esn.solveRidgeRegression(states, targets)
	if err != nil {
		return err
	}
	
	// Fine-tune with gradient descent
	err = esn.gradientDescentOptimization(inputs, targets)
	if err != nil {
		return err
	}
	
	// Update LLM persona mapping based on learned patterns
	esn.updatePersonaMapping()
	
	// Evolve P-System rules based on performance
	esn.evolvePSystemRules()
	
	return nil
}

// Reset reservoir state
func (esn *DeepTreeESN) resetState() {
	for i := range esn.X {
		esn.X[i] = 0.0
		esn.XPrev[i] = 0.0
	}
	
	for i := range esn.Y {
		esn.Y[i] = 0.0
	}
	
	// Reset echo self states
	for level := range esn.EchoSelf.EchoStates {
		for i := range esn.EchoSelf.EchoStates[level] {
			esn.EchoSelf.EchoStates[level][i] = rand.Float64()*0.1 - 0.05
		}
	}
	
	// Reset emotional state to neutral
	esn.EmotionTheory.ValenceArousal[0] = 0.0
	esn.EmotionTheory.ValenceArousal[1] = 0.0
	
	for emotion := range esn.EmotionTheory.EmotionDimensions {
		esn.EmotionTheory.EmotionDimensions[emotion] = 0.0
	}
}

// Solve ridge regression for output weights
func (esn *DeepTreeESN) solveRidgeRegression(states [][]float64, targets [][]float64) error {
	numSamples := len(states)
	if numSamples == 0 {
		return fmt.Errorf("no training samples provided")
	}
	
	// Create state matrix X and target matrix Y
	X := make([][]float64, numSamples)
	Y := make([][]float64, numSamples)
	
	for i := 0; i < numSamples; i++ {
		X[i] = make([]float64, esn.ReservoirSize)
		copy(X[i], states[i])
		
		Y[i] = make([]float64, esn.OutputSize)
		copy(Y[i], targets[i])
	}
	
	// Compute X^T * X + λI
	XTX := esn.matrixMultiplyTranspose(X, X)
	esn.addRidgeRegularization(XTX, esn.RidgeParameter)
	
	// Compute X^T * Y
	XTY := esn.matrixMultiplyTransposeTarget(X, Y)
	
	// Solve (X^T * X + λI) * W = X^T * Y
	Wout, err := esn.solveLeastSquares(XTX, XTY)
	if err != nil {
		return err
	}
	
	// Update output weights
	for i := 0; i < esn.OutputSize; i++ {
		for j := 0; j < esn.ReservoirSize; j++ {
			esn.Wout[i][j] = Wout[i][j]
		}
	}
	
	return nil
}

// Matrix multiplication X^T * X
func (esn *DeepTreeESN) matrixMultiplyTranspose(X [][]float64, Y [][]float64) [][]float64 {
	rows := len(X[0]) // Features
	cols := len(Y[0]) // Features
	result := make([][]float64, rows)
	
	for i := 0; i < rows; i++ {
		result[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			for k := 0; k < len(X); k++ {
				result[i][j] += X[k][i] * Y[k][j]
			}
		}
	}
	
	return result
}

// Matrix multiplication X^T * Y for targets
func (esn *DeepTreeESN) matrixMultiplyTransposeTarget(X [][]float64, Y [][]float64) [][]float64 {
	rows := len(X[0]) // Reservoir size
	cols := len(Y[0]) // Output size
	result := make([][]float64, rows)
	
	for i := 0; i < rows; i++ {
		result[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			for k := 0; k < len(X); k++ {
				result[i][j] += X[k][i] * Y[k][j]
			}
		}
	}
	
	return result
}

// Add ridge regularization to matrix
func (esn *DeepTreeESN) addRidgeRegularization(matrix [][]float64, lambda float64) {
	for i := 0; i < len(matrix); i++ {
		matrix[i][i] += lambda
	}
}

// Solve least squares system using Gaussian elimination
func (esn *DeepTreeESN) solveLeastSquares(A [][]float64, B [][]float64) ([][]float64, error) {
	n := len(A)
	m := len(B[0])
	
	// Create augmented matrix
	augmented := make([][]float64, n)
	for i := 0; i < n; i++ {
		augmented[i] = make([]float64, n+m)
		copy(augmented[i][:n], A[i])
		for j := 0; j < m; j++ {
			augmented[i][n+j] = B[i][j]
		}
	}
	
	// Forward elimination
	for i := 0; i < n; i++ {
		// Find pivot
		maxRow := i
		for k := i + 1; k < n; k++ {
			if math.Abs(augmented[k][i]) > math.Abs(augmented[maxRow][i]) {
				maxRow = k
			}
		}
		
		// Swap rows
		augmented[i], augmented[maxRow] = augmented[maxRow], augmented[i]
		
		// Check for singular matrix
		if math.Abs(augmented[i][i]) < 1e-12 {
			return nil, fmt.Errorf("singular matrix")
		}
		
		// Eliminate column
		for k := i + 1; k < n; k++ {
			factor := augmented[k][i] / augmented[i][i]
			for j := i; j < n+m; j++ {
				augmented[k][j] -= factor * augmented[i][j]
			}
		}
	}
	
	// Back substitution
	X := make([][]float64, n)
	for i := 0; i < n; i++ {
		X[i] = make([]float64, m)
	}
	
	for i := n - 1; i >= 0; i-- {
		for j := 0; j < m; j++ {
			X[i][j] = augmented[i][n+j]
			for k := i + 1; k < n; k++ {
				X[i][j] -= augmented[i][k] * X[k][j]
			}
			X[i][j] /= augmented[i][i]
		}
	}
	
	return X, nil
}

// Gradient descent optimization
func (esn *DeepTreeESN) gradientDescentOptimization(inputs [][]float64, targets [][]float64) error {
	learningRate := esn.GradientDescent.LearningRate
	momentum := esn.GradientDescent.Momentum
	weightDecay := esn.GradientDescent.WeightDecay
	
	for iter := 0; iter < esn.GradientDescent.Iterations; iter++ {
		totalLoss := 0.0
		
		// Shuffle training data
		indices := make([]int, len(inputs))
		for i := range indices {
			indices[i] = i
		}
		esn.shuffleIndices(indices)
		
		// Mini-batch gradient descent
		batchSize := 32
		for batch := 0; batch < len(inputs); batch += batchSize {
			endBatch := batch + batchSize
			if endBatch > len(inputs) {
				endBatch = len(inputs)
			}
			
			// Compute gradients for batch
			gradWout := make([][]float64, esn.OutputSize)
			for i := range gradWout {
				gradWout[i] = make([]float64, esn.ReservoirSize)
			}
			
			batchLoss := 0.0
			for i := batch; i < endBatch; i++ {
				idx := indices[i]
				
				// Forward pass
				esn.resetState()
				output := esn.Forward(inputs[idx])
				
				// Compute loss
				loss := esn.computeLoss(output, targets[idx])
				batchLoss += loss
				
				// Compute gradients
				esn.computeOutputGradients(output, targets[idx], gradWout)
			}
			
			batchSize := float64(endBatch - batch)
			batchLoss /= batchSize
			totalLoss += batchLoss
			
			// Normalize gradients
			for i := range gradWout {
				for j := range gradWout[i] {
					gradWout[i][j] /= batchSize
				}
			}
			
			// Apply gradients with momentum and weight decay
			esn.applyGradients(gradWout, learningRate, momentum, weightDecay)
		}
		
		totalLoss /= float64(len(inputs) / batchSize)
		
		// Check convergence
		if totalLoss < esn.GradientDescent.Tolerance {
			break
		}
		
		// Learning rate decay
		if iter%100 == 0 && iter > 0 {
			learningRate *= 0.95
		}
	}
	
	return nil
}

// Shuffle array of indices
func (esn *DeepTreeESN) shuffleIndices(indices []int) {
	for i := len(indices) - 1; i > 0; i-- {
		j := rand.Intn(i + 1)
		indices[i], indices[j] = indices[j], indices[i]
	}
}

// Compute loss between output and target
func (esn *DeepTreeESN) computeLoss(output []float64, target []float64) float64 {
	loss := 0.0
	for i := range output {
		diff := output[i] - target[i]
		loss += diff * diff
	}
	return loss / 2.0
}

// Compute gradients for output weights
func (esn *DeepTreeESN) computeOutputGradients(output []float64, target []float64, gradWout [][]float64) {
	// Compute output error
	outputError := make([]float64, esn.OutputSize)
	for i := range outputError {
		outputError[i] = output[i] - target[i]
		// Apply derivative of tanh activation
		outputError[i] *= (1.0 - output[i]*output[i])
	}
	
	// Compute gradients
	for i := range gradWout {
		for j := range gradWout[i] {
			gradWout[i][j] += outputError[i] * esn.X[j]
		}
	}
}

// Apply gradients with momentum and weight decay
func (esn *DeepTreeESN) applyGradients(gradWout [][]float64, learningRate, momentum, weightDecay float64) {
	// Update output weights
	for i := range esn.Wout {
		for j := range esn.Wout[i] {
			// Weight decay
			grad := gradWout[i][j] + weightDecay*esn.Wout[i][j]
			
			// Momentum update
			esn.GradientDescent.VelocityWout[i][j] = momentum*esn.GradientDescent.VelocityWout[i][j] - 
				learningRate*grad
			
			// Apply update
			esn.Wout[i][j] += esn.GradientDescent.VelocityWout[i][j]
		}
	}
}

// Update LLM persona mapping based on learned patterns
func (esn *DeepTreeESN) updatePersonaMapping() {
	// Analyze reservoir node activations to update trait mappings
	nodeActivations := make([]float64, esn.ReservoirSize)
	
	// Compute average activation levels
	for i := range nodeActivations {
		nodeActivations[i] = math.Abs(esn.X[i])
	}
	
	// Update character traits based on node activations
	for nodeID, trait := range esn.LLMPersona.ReservoirMapping {
		if nodeID < len(nodeActivations) {
			activation := nodeActivations[nodeID]
			
			// Update trait strength based on activation
			currentTrait := esn.LLMPersona.CharacterTraits[trait]
			newTrait := 0.9*currentTrait + 0.1*activation
			esn.LLMPersona.CharacterTraits[trait] = math.Max(0.0, math.Min(1.0, newTrait))
		}
	}
	
	// Update self-model traits based on LLM persona
	for trait, value := range esn.LLMPersona.CharacterTraits {
		if _, exists := esn.EchoSelf.SelfModel.Traits[trait]; exists {
			esn.EchoSelf.SelfModel.Traits[trait] = 0.95*esn.EchoSelf.SelfModel.Traits[trait] + 0.05*value
		}
	}
	
	// Update hyperparameters based on performance
	esn.adaptHyperParameters()
}

// Adapt hyperparameters based on system performance
func (esn *DeepTreeESN) adaptHyperParameters() {
	// Measure system stability
	stateVariance := 0.0
	for i := range esn.X {
		stateVariance += esn.X[i] * esn.X[i]
	}
	stateVariance /= float64(len(esn.X))
	
	// Adapt spectral radius based on stability
	if stateVariance > 1.0 {
		// Too chaotic, reduce spectral radius
		esn.LLMPersona.HyperParameters.SpectralRadius *= 0.99
		esn.SpectralRadius = esn.LLMPersona.HyperParameters.SpectralRadius
		esn.normalizeSpectralRadius()
	} else if stateVariance < 0.1 {
		// Too stable, increase spectral radius
		esn.LLMPersona.HyperParameters.SpectralRadius *= 1.01
		esn.SpectralRadius = esn.LLMPersona.HyperParameters.SpectralRadius
		esn.normalizeSpectralRadius()
	}
	
	// Adapt leaking rate based on temporal dynamics
	stateChange := 0.0
	for i := range esn.X {
		stateChange += math.Abs(esn.X[i] - esn.XPrev[i])
	}
	stateChange /= float64(len(esn.X))
	
	if stateChange < 0.01 {
		// Increase leaking rate for more responsiveness
		esn.LLMPersona.HyperParameters.LeakingRate = math.Min(1.0, esn.LLMPersona.HyperParameters.LeakingRate*1.01)
		esn.LeakingRate = esn.LLMPersona.HyperParameters.LeakingRate
	} else if stateChange > 0.1 {
		// Decrease leaking rate for more stability
		esn.LLMPersona.HyperParameters.LeakingRate = math.Max(0.01, esn.LLMPersona.HyperParameters.LeakingRate*0.99)
		esn.LeakingRate = esn.LLMPersona.HyperParameters.LeakingRate
	}
}

// Evolve P-System rules based on performance
func (esn *DeepTreeESN) evolvePSystemRules() {
	// Evaluate rule effectiveness
	for _, rule := range esn.RuleSystem.CommunicationRules {
		esn.evaluateRulePerformance(rule)
	}
	
	for _, rule := range esn.RuleSystem.DivisionRules {
		esn.evaluateRulePerformance(rule)
	}
	
	for _, rule := range esn.RuleSystem.DissolutionRules {
		esn.evaluateRulePerformance(rule)
	}
	
	// Generate new rules through genetic programming
	esn.generateNewRules()
	
	// Prune ineffective rules
	esn.pruneRules()
}

// Evaluate rule performance based on system dynamics
func (esn *DeepTreeESN) evaluateRulePerformance(rule *MembraneRule) {
	// Simplified performance evaluation
	// In practice, this would involve more sophisticated metrics
	
	// Base performance on system stability and emotional well-being
	stability := 1.0 / (1.0 + math.Abs(esn.EmotionTheory.ValenceArousal[1])) // Lower arousal = more stable
	wellbeing := (esn.EmotionTheory.ValenceArousal[0] + 1.0) / 2.0           // Positive valence = better
	
	performance := (stability + wellbeing) / 2.0
	
	// Update rule probability based on performance
	if performance > 0.6 {
		rule.Probability = math.Min(1.0, rule.Probability*1.01)
	} else if performance < 0.4 {
		rule.Probability = math.Max(0.01, rule.Probability*0.99)
	}
}

// Generate new rules through evolutionary process
func (esn *DeepTreeESN) generateNewRules() {
	// Generate new communication rules
	if rand.Float64() < 0.1 { // 10% chance to generate new rule
		newRule := &MembraneRule{
			Condition:   make(map[string]int),
			Action:      make(map[string]int),
			Priority:    rand.Intn(10) + 1,
			Probability: rand.Float64() * 0.5,
		}
		
		// Random condition
		objects := []string{"a", "b", "c", "d"}
		for _, obj := range objects {
			if rand.Float64() < 0.3 {
				newRule.Condition[obj] = rand.Intn(3) + 1
			}
		}
		
		// Random action
		for _, obj := range objects {
			if rand.Float64() < 0.3 {
				change := rand.Intn(3) - 1 // -1, 0, or 1
				if change != 0 {
					newRule.Action[obj] = change
				}
			}
		}
		
		// Add rule if it's valid
		if len(newRule.Condition) > 0 && len(newRule.Action) > 0 {
			esn.RuleSystem.CommunicationRules = append(esn.RuleSystem.CommunicationRules, newRule)
		}
	}
}

// Prune ineffective rules
func (esn *DeepTreeESN) pruneRules() {
	// Remove rules with very low probability
	threshold := 0.01
	
	// Prune communication rules
	filteredRules := make([]*MembraneRule, 0)
	for _, rule := range esn.RuleSystem.CommunicationRules {
		if rule.Probability >= threshold {
			filteredRules = append(filteredRules, rule)
		}
	}
	esn.RuleSystem.CommunicationRules = filteredRules
	
	// Prune division rules
	filteredDivisionRules := make([]*MembraneRule, 0)
	for _, rule := range esn.RuleSystem.DivisionRules {
		if rule.Probability >= threshold {
			filteredDivisionRules = append(filteredDivisionRules, rule)
		}
	}
	esn.RuleSystem.DivisionRules = filteredDivisionRules
	
	// Prune dissolution rules
	filteredDissolutionRules := make([]*MembraneRule, 0)
	for _, rule := range esn.RuleSystem.DissolutionRules {
		if rule.Probability >= threshold {
			filteredDissolutionRules = append(filteredDissolutionRules, rule)
		}
	}
	esn.RuleSystem.DissolutionRules = filteredDissolutionRules
}

// Learn from emotional episodes to improve affective responses
func (esn *DeepTreeESN) LearnFromEmotion() {
	// Analyze emotional memory patterns
	esn.analyzeEmotionalPatterns()
	
	// Update emotion regulation strategies
	esn.updateEmotionRegulation()
	
	// Adapt motivational systems
	esn.adaptMotivationalSystems()
	
	// Update goal priorities based on emotional outcomes
	esn.updateGoalPriorities()
}

// Analyze patterns in emotional memory
func (esn *DeepTreeESN) analyzeEmotionalPatterns() {
	memory := esn.AffectiveAgent.AffectiveMemory
	
	if len(memory.ShortTermMemory) < 10 {
		return // Need sufficient data for analysis
	}
	
	// Analyze valence-outcome correlations
	positiveOutcomes := 0
	totalEpisodes := 0
	
	for _, episode := range memory.ShortTermMemory {
		totalEpisodes++
		if episode.Outcome > 0 {
			positiveOutcomes++
		}
	}
	
	positiveRatio := float64(positiveOutcomes) / float64(totalEpisodes)
	
	// Update self-esteem based on outcome patterns
	targetSelfEsteem := positiveRatio
	esn.EchoSelf.SelfModel.SelfEsteem = 0.9*esn.EchoSelf.SelfModel.SelfEsteem + 0.1*targetSelfEsteem
	
	// Analyze emotion-context relationships
	for emotionName := range esn.EmotionTheory.EmotionDimensions {
		esn.analyzeEmotionContext(emotionName)
	}
}

// Analyze how specific emotions relate to contexts and outcomes
func (esn *DeepTreeESN) analyzeEmotionContext(emotionName string) {
	memory := esn.AffectiveAgent.AffectiveMemory
	
	emotionSum := 0.0
	outcomeSum := 0.0
	count := 0
	
	for _, episode := range memory.ShortTermMemory {
		if emotionValue, exists := episode.Emotion[emotionName]; exists {
			emotionSum += emotionValue
			outcomeSum += episode.Outcome * emotionValue // Weight outcome by emotion intensity
			count++
		}
	}
	
	if count > 0 {
		avgEmotion := emotionSum / float64(count)
		avgWeightedOutcome := outcomeSum / emotionSum
		_ = avgEmotion // Use variable to avoid warning
		
		// Update emotion regulation strategy based on this emotion's effectiveness
		switch emotionName {
		case "joy":
			if avgWeightedOutcome > 0 {
				// Joy leads to positive outcomes, reduce suppression
				esn.EmotionTheory.EmotionRegulation.EmotionalSuppression *= 0.99
			}
		case "fear":
			if avgWeightedOutcome < 0 {
				// Fear leads to negative outcomes, increase cognitive reappraisal
				esn.EmotionTheory.EmotionRegulation.CognitiveReappraisal = 
					math.Min(1.0, esn.EmotionTheory.EmotionRegulation.CognitiveReappraisal*1.01)
			}
		case "anger":
			if avgWeightedOutcome < 0 {
				// Anger leads to negative outcomes, increase mindfulness
				esn.EmotionTheory.EmotionRegulation.Mindfulness = 
					math.Min(1.0, esn.EmotionTheory.EmotionRegulation.Mindfulness*1.01)
			}
		}
	}
}

// Update emotion regulation strategies based on learning
func (esn *DeepTreeESN) updateEmotionRegulation() {
	// Normalize regulation strategies to ensure they sum to reasonable values
	totalRegulation := esn.EmotionTheory.EmotionRegulation.CognitiveReappraisal +
		esn.EmotionTheory.EmotionRegulation.EmotionalSuppression +
		esn.EmotionTheory.EmotionRegulation.Mindfulness +
		esn.EmotionTheory.EmotionRegulation.ExpressionModulation
	
	if totalRegulation > 2.0 {
		scale := 2.0 / totalRegulation
		esn.EmotionTheory.EmotionRegulation.CognitiveReappraisal *= scale
		esn.EmotionTheory.EmotionRegulation.EmotionalSuppression *= scale
		esn.EmotionTheory.EmotionRegulation.Mindfulness *= scale
		esn.EmotionTheory.EmotionRegulation.ExpressionModulation *= scale
	}
}

// Adapt motivational systems based on goal achievement
func (esn *DeepTreeESN) adaptMotivationalSystems() {
	for driveName, drive := range esn.AffectiveAgent.MotivationalSystems {
		// Find related goals
		relatedGoalProgress := 0.0
		relatedGoalCount := 0
		
		for _, goal := range esn.AffectiveAgent.GoalHierarchy {
			// Simple matching based on description keywords
			if esn.goalRelatedToDrive(goal.Description, driveName) {
				relatedGoalProgress += goal.Progress
				relatedGoalCount++
			}
		}
		
		if relatedGoalCount > 0 {
			avgProgress := relatedGoalProgress / float64(relatedGoalCount)
			
			// Update drive satisfaction based on related goal progress
			drive.Satisfaction = 0.8*drive.Satisfaction + 0.2*avgProgress
			
			// Adjust drive intensity based on satisfaction
			if drive.Satisfaction < 0.3 {
				// Low satisfaction, increase drive intensity
				drive.Intensity = math.Min(1.0, drive.Intensity*1.05)
			} else if drive.Satisfaction > 0.8 {
				// High satisfaction, slightly reduce drive intensity
				drive.Intensity = math.Max(0.1, drive.Intensity*0.98)
			}
		}
	}
}

// Check if a goal is related to a motivational drive
func (esn *DeepTreeESN) goalRelatedToDrive(goalDescription, driveName string) bool {
	goalLower := strings.ToLower(goalDescription)
	driveLower := strings.ToLower(driveName)
	
	switch driveLower {
	case "achievement":
		return strings.Contains(goalLower, "achieve") || strings.Contains(goalLower, "accomplish") || 
			strings.Contains(goalLower, "success")
	case "affiliation":
		return strings.Contains(goalLower, "connect") || strings.Contains(goalLower, "social") || 
			strings.Contains(goalLower, "relationship")
	case "power":
		return strings.Contains(goalLower, "control") || strings.Contains(goalLower, "influence") || 
			strings.Contains(goalLower, "lead")
	case "autonomy":
		return strings.Contains(goalLower, "independent") || strings.Contains(goalLower, "freedom") || 
			strings.Contains(goalLower, "choice")
	case "competence":
		return strings.Contains(goalLower, "learn") || strings.Contains(goalLower, "skill") || 
			strings.Contains(goalLower, "master")
	}
	
	return false
}

// Update goal priorities based on emotional and motivational state
func (esn *DeepTreeESN) updateGoalPriorities() {
	for _, goal := range esn.AffectiveAgent.GoalHierarchy {
		// Update priority based on current emotional state and motivational drives
		emotionalRelevance := 0.0
		
		// Calculate how well this goal aligns with current emotions
		for emotionName, emotionValue := range esn.EmotionTheory.EmotionDimensions {
			if goalEmotion, exists := goal.Emotion[emotionName]; exists {
				emotionalRelevance += emotionValue * goalEmotion
			}
		}
		
		// Calculate motivational relevance
		motivationalRelevance := 0.0
		motivationalCount := 0
		
		for driveName, drive := range esn.AffectiveAgent.MotivationalSystems {
			if esn.goalRelatedToDrive(goal.Description, driveName) {
				motivationalRelevance += drive.Intensity * (1.0 - drive.Satisfaction)
				motivationalCount++
			}
		}
		
		if motivationalCount > 0 {
			motivationalRelevance /= float64(motivationalCount)
		}
		
		// Combine emotional and motivational relevance
		newPriority := (emotionalRelevance + motivationalRelevance) / 2.0
		
		// Update priority with smoothing
		goal.Priority = 0.8*goal.Priority + 0.2*newPriority
		
		// Ensure priority stays in valid range
		goal.Priority = math.Max(0.0, math.Min(1.0, goal.Priority))
	}
	
	// Sort goals by priority (optional, for easier access to high-priority goals)
	// This would be implemented if needed for goal scheduling
}