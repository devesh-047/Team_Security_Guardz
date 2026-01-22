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
    
    // Display generated image
    displayImage(result.generated_image);
    
    // Display AI interpretation
    displayInterpretation(result.ai_interpretation);
    
    // Display art prompt
    displayPrompt(result.ai_interpretation?.art_prompt);
    
    // Display reasoning chain
    displayReasoning(result.ai_interpretation?.reasoning_chain);
    
    // Display motion descriptors
    displayDescriptors(result.motion_descriptors);
    
    // Update footer
    updateFooter(result);
}

function displayImage(imageData) {
    if (imageData) {
        elements.generatedImage.src = imageData;
        elements.generatedImage.classList.remove('hidden');
        elements.imagePlaceholder.classList.add('hidden');
    }
}

function displayInterpretation(interpretation) {
    if (!interpretation) {
        elements.interpretationContent.innerHTML = `
            <p class="interpretation-placeholder">
                The AI will explain what your motion expresses...
            </p>
        `;
        return;
    }
    
    let html = '';
    
    // Add abstract badge if applicable
    if (interpretation.is_abstract) {
        html += `<span class="abstract-badge">Abstract Mode</span>`;
    }
    
    // Add interpretation text
    html += `<p class="interpretation-text">${escapeHtml(interpretation.interpretation)}</p>`;
    
    elements.interpretationContent.innerHTML = html;
    
    // Update confidence meter
    const confidence = interpretation.confidence || 0;
    elements.confidenceFill.style.width = `${confidence * 100}%`;
    elements.confidenceValue.textContent = `${Math.round(confidence * 100)}%`;
}

function displayPrompt(prompt) {
    if (prompt) {
        elements.promptText.textContent = prompt;
    } else {
        elements.promptText.textContent = 'Awaiting motion interpretation...';
    }
}

function displayReasoning(reasoning) {
    if (reasoning) {
        elements.reasoningText.textContent = reasoning;
        // Expand the reasoning panel to show content
        document.getElementById('reasoning-panel').classList.remove('collapsed');
    } else {
        elements.reasoningText.textContent = 'AI reasoning will appear here...';
    }
}

function displayDescriptors(descriptors) {
    if (!descriptors) {
        elements.descriptorsGrid.innerHTML = '<p class="text-muted">No data yet</p>';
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
