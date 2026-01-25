/**
 * Air-to-Art Sculptor - Frontend Application
 * 
 * Handles:
 * - Demo motion generation
 * - Real-time status updates
 * - Result display and visualization
 * - AI reasoning transparency
 * 
 * Design Philosophy:
 * - User should understand WHY the image looks the way it does
 * - AI reasoning must feel intentional
 * - No clutter, no debug spam
 * 
 * CRITICAL RENDERING RULES:
 * - ONLY branch on response.arbitration.mode
 * - NEVER render if render_path === false
 * - NO_MOTION: show nothing, prompt to start
 * - ABSTRACT_ART: render abstract only, no shapes
 * - PARTIAL_SHAPE: render faint path + explanation
 * - SHAPE_DETECTED: render reconstructed path + shape
 */

// ==================== STATE ==================== //

const state = {
    isProcessing: false,
    lastResult: null,
    pollInterval: null
};

// ==================== DOM ELEMENTS ==================== //

const elements = {
    // Status
    statusIndicator: document.getElementById('status-indicator'),
    statusDetails: document.getElementById('status-details'),
    
    // Image
    imagePlaceholder: document.getElementById('image-placeholder'),
    generatedImage: document.getElementById('generated-image'),
    imageContainer: document.getElementById('image-container'),
    
    // Interpretation
    interpretationContent: document.getElementById('interpretation-content'),
    confidenceFill: document.getElementById('confidence-fill'),
    confidenceValue: document.getElementById('confidence-value'),
    
    // Prompt
    promptText: document.getElementById('prompt-text'),
    
    // Reasoning
    reasoningText: document.getElementById('reasoning-text'),
    
    // Descriptors
    descriptorsGrid: document.getElementById('descriptors-grid'),
    
    // Loading
    loadingOverlay: document.getElementById('loading-overlay'),
    loadingText: document.getElementById('loading-text'),
    stagePhysics: document.getElementById('stage-physics'),
    stageInterpretation: document.getElementById('stage-interpretation'),
    stageArtwork: document.getElementById('stage-artwork'),
    
    // Footer
    lastUpdate: document.getElementById('last-update'),
    deviceId: document.getElementById('device-id')
};

// ==================== INITIALIZATION ==================== //

document.addEventListener('DOMContentLoaded', () => {
    initializeDemoButtons();
    startPolling();
    console.log('Air-to-Art Sculptor initialized');
});

function initializeDemoButtons() {
    const demoButtons = document.querySelectorAll('.demo-btn');
    
    demoButtons.forEach(btn => {
        btn.addEventListener('click', async () => {
            const motionType = btn.dataset.type;
            await triggerDemoMotion(motionType);
        });
    });
}

// ==================== DEMO MOTION ==================== //

async function triggerDemoMotion(motionType) {
    if (state.isProcessing) {
        console.log('Already processing, please wait...');
        return;
    }
    
    state.isProcessing = true;
    showLoading(true);
    updateStatus('processing', `Processing ${motionType} motion...`);
    disableDemoButtons(true);
    
    try {
        // Simulate staged processing
        await simulateStage('physics', 500);
        await simulateStage('interpretation', 800);
        await simulateStage('artwork', 1000);
        
        // Make API call
        const response = await fetch(`/demo_motion?type=${motionType}`, {
            method: 'POST'
        });
        
        const result = await response.json();
        
        if (result.status === 'success') {
            displayResult(result);
            updateStatus('complete', 'Motion processed successfully');
        } else {
            throw new Error(result.message || 'Unknown error');
        }
        
    } catch (error) {
        console.error('Demo motion failed:', error);
        updateStatus('error', `Error: ${error.message}`);
    } finally {
        state.isProcessing = false;
        showLoading(false);
        disableDemoButtons(false);
    }
}

function simulateStage(stage, duration) {
    return new Promise(resolve => {
        const stageElement = document.getElementById(`stage-${stage}`);
        if (stageElement) {
            stageElement.classList.add('active');
            stageElement.querySelector('.stage-icon').textContent = '⏳';
        }
        
        setTimeout(() => {
            if (stageElement) {
                stageElement.classList.remove('active');
                stageElement.classList.add('complete');
                stageElement.querySelector('.stage-icon').textContent = '✓';
            }
            resolve();
        }, duration);
    });
}

// ==================== POLLING ==================== //

function startPolling() {
    // Poll for updates from ESP8266 every 2 seconds
    state.pollInterval = setInterval(async () => {
        if (state.isProcessing) return;
        
        try {
            const response = await fetch('/latest_result');
            const result = await response.json();
            
            if (result.status === 'success') {
                // Check if this is a new result
                if (!state.lastResult || result.timestamp !== state.lastResult.timestamp) {
                    displayResult(result);
                    updateStatus('complete', 'New motion received');
                }
            }
        } catch (error) {
            // Silently ignore polling errors
        }
    }, 2000);
}

// ==================== DISPLAY RESULT ==================== //

function displayResult(result) {
    state.lastResult = result;
    
    // CRITICAL: Branch ONLY on arbitration.mode
    const arbitration = result.arbitration || {};
    const mode = arbitration.mode || 'abstract_art';
    const renderPath = arbitration.render_path === true;
    
    // Handle display based on mode
    switch (mode) {
        case 'no_motion':
            displayNoMotion(result);
            break;
        case 'shape_detected':
            displayShapeDetected(result, renderPath);
            break;
        case 'partial_shape':
            displayPartialShape(result, renderPath);
            break;
        case 'abstract_art':
        default:
            displayAbstractArt(result, renderPath);
            break;
    }
    
    // Update footer
    updateFooter(result);
}

function displayNoMotion(result) {
    // NO_MOTION: Show nothing, prompt to start drawing
    
    // Hide any generated image
    if (elements.generatedImage) {
        elements.generatedImage.classList.add('hidden');
    }
    if (elements.imagePlaceholder) {
        elements.imagePlaceholder.classList.remove('hidden');
        elements.imagePlaceholder.innerHTML = `
            <div class="no-motion-message">
                <p>✋ No motion detected</p>
                <p class="hint">Start drawing in the air to create art!</p>
            </div>
        `;
    }
    
    // Hide confidence meter
    hideConfidenceMeter();
    
    // Show minimal interpretation
    if (elements.interpretationContent) {
        elements.interpretationContent.innerHTML = `
            <p class="interpretation-placeholder">
                Waiting for motion... Move your hand to begin creating.
            </p>
        `;
    }
    
    // Clear descriptors or show minimal
    displayDescriptors(null);
}

function displayShapeDetected(result, renderPath) {
    // SHAPE_DETECTED: Render reconstructed path + shape art
    
    // Display generated image if available
    displayImage(result.generated_image);
    
    // Display AI interpretation
    displayInterpretation(result.ai_interpretation, 'shape_detected');
    
    // Show confidence meter for shapes
    showConfidenceMeter(result.arbitration?.shape_confidence || result.ai_interpretation?.confidence);
    
    // Display shape info in prompt
    const shapeType = result.arbitration?.detected_shape || 'shape';
    const confidence = result.arbitration?.shape_confidence || 0;
    displayPrompt(result.ai_interpretation?.art_prompt, `${shapeType} (${Math.round(confidence * 100)}%)`);
    
    // Display reasoning
    displayReasoning(result.ai_interpretation?.reasoning_chain || result.arbitration?.decision_reasoning);
    
    // Display motion descriptors
    displayDescriptors(result.motion_descriptors);
    
    // Render path if enabled
    if (renderPath && result.reconstructed_path && result.reconstructed_path.length > 0) {
        // Path rendering would go here if we had a canvas
        console.log('Shape path available:', result.reconstructed_path.length, 'points');
    }
}

function displayPartialShape(result, renderPath) {
    // PARTIAL_SHAPE: Render faint path + explanation
    
    // Display generated image if available (may be abstract interpretation of attempt)
    displayImage(result.generated_image);
    
    // Display interpretation with partial shape context
    displayInterpretation(result.ai_interpretation, 'partial_shape');
    
    // Show confidence meter (lower)
    showConfidenceMeter(result.arbitration?.shape_confidence || 0.4);
    
    // Display what was attempted
    const attemptedShape = result.arbitration?.attempted_shape || 'shape';
    const issues = result.arbitration?.partial_match_info || '';
    displayPrompt(result.ai_interpretation?.art_prompt, `Attempted: ${attemptedShape}`);
    
    // Display reasoning explaining why it failed
    displayReasoning(result.ai_interpretation?.reasoning_chain || result.arbitration?.decision_reasoning);
    
    // Display motion descriptors
    displayDescriptors(result.motion_descriptors);
}

function displayAbstractArt(result, renderPath) {
    // ABSTRACT_ART: Render abstract art ONLY, no geometric shapes
    
    // Display generated image
    displayImage(result.generated_image);
    
    // Display AI interpretation with abstract badge
    displayInterpretation(result.ai_interpretation, 'abstract_art');
    
    // Hide confidence meter for abstract (not meaningful)
    hideConfidenceMeter();
    
    // Display art prompt
    displayPrompt(result.ai_interpretation?.art_prompt);
    
    // Display reasoning
    displayReasoning(result.ai_interpretation?.reasoning_chain);
    
    // Display motion descriptors
    displayDescriptors(result.motion_descriptors);
}

function displayImage(imageData) {
    // CRITICAL: Only display if we actually have an image
    if (imageData && imageData.length > 0) {
        if (elements.generatedImage) {
            elements.generatedImage.src = imageData;
            elements.generatedImage.classList.remove('hidden');
        }
        if (elements.imagePlaceholder) {
            elements.imagePlaceholder.classList.add('hidden');
        }
    } else {
        // No image - show placeholder
        if (elements.generatedImage) {
            elements.generatedImage.classList.add('hidden');
        }
        if (elements.imagePlaceholder) {
            elements.imagePlaceholder.classList.remove('hidden');
        }
    }
}

function displayInterpretation(interpretation, mode) {
    if (!interpretation || !elements.interpretationContent) {
        if (elements.interpretationContent) {
            elements.interpretationContent.innerHTML = `
                <p class="interpretation-placeholder">
                    The AI will explain what your motion expresses...
                </p>
            `;
        }
        return;
    }
    
    let html = '';
    
    // Add mode-specific badge
    if (mode === 'abstract_art' || interpretation.is_abstract) {
        html += `<span class="mode-badge abstract-badge">Abstract Mode</span>`;
    } else if (mode === 'shape_detected') {
        html += `<span class="mode-badge shape-badge">Shape Detected</span>`;
    } else if (mode === 'partial_shape') {
        html += `<span class="mode-badge partial-badge">Partial Match</span>`;
    }
    
    // Add interpretation text
    html += `<p class="interpretation-text">${escapeHtml(interpretation.interpretation)}</p>`;
    
    elements.interpretationContent.innerHTML = html;
}

function showConfidenceMeter(confidence) {
    const conf = confidence || 0;
    if (elements.confidenceFill) {
        elements.confidenceFill.style.width = `${conf * 100}%`;
        elements.confidenceFill.parentElement?.classList.remove('hidden');
    }
    if (elements.confidenceValue) {
        elements.confidenceValue.textContent = `${Math.round(conf * 100)}%`;
    }
}

function hideConfidenceMeter() {
    if (elements.confidenceFill) {
        elements.confidenceFill.parentElement?.classList.add('hidden');
    }
}

function displayPrompt(prompt, shapeInfo) {
    if (elements.promptText) {
        if (prompt) {
            let text = prompt;
            if (shapeInfo) {
                text = `[${shapeInfo}] ${prompt}`;
            }
            elements.promptText.textContent = text;
        } else {
            elements.promptText.textContent = 'Awaiting motion interpretation...';
        }
    }
}

function displayReasoning(reasoning) {
    if (elements.reasoningText) {
        if (reasoning) {
            elements.reasoningText.textContent = reasoning;
            // Expand the reasoning panel to show content
            const panel = document.getElementById('reasoning-panel');
            if (panel) {
                panel.classList.remove('collapsed');
            }
        } else {
            elements.reasoningText.textContent = 'AI reasoning will appear here...';
        }
    }
}

function displayDescriptors(descriptors) {
    if (!elements.descriptorsGrid) return;
    
    if (!descriptors) {
        elements.descriptorsGrid.innerHTML = '<p class="text-muted">No motion data</p>';
        return;
    }
    
    // Select key descriptors to display
    const keyDescriptors = [
        { label: 'Confidence', value: formatPercent(descriptors.confidence?.motion_confidence) },
        { label: 'Smoothness', value: formatPercent(descriptors.smoothness?.score) },
        { label: 'Curvature', value: formatNumber(descriptors.curvature?.mean) },
        { label: 'Energy', value: formatNumber(descriptors.energy?.total) },
        { label: 'Closure', value: formatPercent(descriptors.closure?.closure_ratio) },
        { label: 'Dimension', value: formatNumber(descriptors.dimensionality?.value) },
        { label: 'Dir Changes', value: descriptors.direction_changes?.count || 0 },
        { label: 'Rhythm', value: formatPercent(descriptors.rhythm?.regularity) }
    ];
    
    let html = '';
    keyDescriptors.forEach(desc => {
        html += `
            <div class="descriptor-item">
                <div class="descriptor-label">${desc.label}</div>
                <div class="descriptor-value">${desc.value}</div>
            </div>
        `;
    });
    
    elements.descriptorsGrid.innerHTML = html;
    
    // Expand descriptors panel
    document.getElementById('descriptors-panel').classList.remove('collapsed');
}

// ==================== UI HELPERS ==================== //

function updateStatus(status, message) {
    const indicator = elements.statusIndicator;
    const dot = indicator.querySelector('.status-dot');
    const text = indicator.querySelector('.status-text');
    
    // Remove all status classes
    dot.className = 'status-dot ' + status;
    text.textContent = message;
    
    // Update details
    const details = {
        waiting: 'Connect your ESP8266 device or use demo mode below.',
        recording: 'Capturing motion data from sensor...',
        processing: 'Running physics pipeline and AI interpretation...',
        complete: 'Motion processed and artwork generated!',
        error: 'An error occurred. Please try again.'
    };
    
    elements.statusDetails.innerHTML = `<p>${details[status] || ''}</p>`;
}

function showLoading(show) {
    if (show) {
        elements.loadingOverlay.classList.remove('hidden');
        // Reset stages
        ['physics', 'interpretation', 'artwork'].forEach(stage => {
            const el = document.getElementById(`stage-${stage}`);
            if (el) {
                el.classList.remove('active', 'complete');
                el.querySelector('.stage-icon').textContent = '⏳';
            }
        });
    } else {
        elements.loadingOverlay.classList.add('hidden');
    }
}

function disableDemoButtons(disabled) {
    const buttons = document.querySelectorAll('.demo-btn');
    buttons.forEach(btn => {
        btn.disabled = disabled;
    });
}

function updateFooter(result) {
    if (result.timestamp) {
        const date = new Date(result.timestamp);
        elements.lastUpdate.textContent = `Last update: ${date.toLocaleTimeString()}`;
    }
    
    if (result.device_id) {
        elements.deviceId.textContent = `Device: ${result.device_id}`;
    }
}

function togglePanel(panelId) {
    const panel = document.getElementById(panelId);
    if (panel) {
        panel.classList.toggle('collapsed');
    }
}

// Make togglePanel available globally
window.togglePanel = togglePanel;

// ==================== FORMATTERS ==================== //

function formatPercent(value) {
    if (value === undefined || value === null) return '--';
    return `${Math.round(value * 100)}%`;
}

function formatNumber(value, decimals = 2) {
    if (value === undefined || value === null) return '--';
    return Number(value).toFixed(decimals);
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ==================== ERROR HANDLING ==================== //

window.onerror = function(message, source, lineno, colno, error) {
    console.error('Global error:', message, source, lineno);
    // Don't show error UI for minor issues
    return true;
};
