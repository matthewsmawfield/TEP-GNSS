#!/usr/bin/env node

const fs = require('fs');
const path = require('path');

function decodeEntities(text) {
        const named = {
            amp: '&', lt: '<', gt: '>', quot: '"', apos: "'",
            nbsp: ' ', thinsp: ' ', ensp: ' ', emsp: ' ',
            mdash: '—', ndash: '–', minus: '−',
            lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”',
            sbquo: '‚', bdquo: '„', hellip: '…', sect: '§', deg: '°',
            bull: '•', middot: '·', dagger: '†', Dagger: '‡', permil: '‰',
            plusmn: '±', times: '×', divide: '÷',
            ne: '≠', le: '≤', ge: '≥', sim: '∼', approx: '≈', asymp: '≈', equiv: '≡',
            prop: '∝', varpi: 'ϖ', gg: '≫', ll: '≪', gsim: '≳', lsim: '≲',
            infin: '∞', radic: '√', sup1: '¹', sup2: '²', sup3: '³',
            prime: '′', Prime: '″', sum: '∑', prod: '∏', part: '∂', nabla: '∇',
            int: '∫', forall: '∀', exist: '∃', empty: '∅', isin: '∈', notin: '∉',
            perp: '⊥', oplus: '⊕', otimes: '⊗', Box: '□',
            sup: '⊃', sub: '⊂', supe: '⊇', sube: '⊆', cap: '∩', cup: '∪',
            wedge: '∧', vee: '∨', odot: '⊙', sdot: '⋅', circ: '∘', ell: 'ℓ',
            hbar: 'ħ', micro: 'µ', pm: '±', oint: '∮', Oscr: '𝒪',
            rarr: '→', larr: '←', harr: '↔', rArr: '⇒', lArr: '⇐', hArr: '⇔',
            alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', zeta: 'ζ',
            eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ',
            nu: 'ν', xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ',
            upsilon: 'υ', phi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
            Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ',
            Pi: 'Π', Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
            vartheta: 'ϑ', thetasym: 'ϑ', varphi: 'ϕ',
            aacute: 'á', Aacute: 'Á', agrave: 'à', Agrave: 'À', acirc: 'â', Acirc: 'Â', auml: 'ä', Auml: 'Ä', atilde: 'ã', Atilde: 'Ã', aring: 'å', Aring: 'Å',
            eacute: 'é', Eacute: 'É', egrave: 'è', Egrave: 'È', ecirc: 'ê', Ecirc: 'Ê', euml: 'ë', Euml: 'Ë',
            iacute: 'í', Iacute: 'Í', igrave: 'ì', Igrave: 'Ì', icirc: 'î', Icirc: 'Î', iuml: 'ï', Iuml: 'Ï',
            oacute: 'ó', Oacute: 'Ó', ograve: 'ò', Ograve: 'Ò', ocirc: 'ô', Ocirc: 'Ô', ouml: 'ö', Ouml: 'Ö', otilde: 'õ', Otilde: 'Õ',
            uacute: 'ú', Uacute: 'Ú', ugrave: 'ù', Ugrave: 'Ù', ucirc: 'û', Ucirc: 'Û', uuml: 'ü', Uuml: 'Ü',
            yacute: 'ý', Yacute: 'Ý', yuml: 'ÿ',
            ccedil: 'ç', Ccedil: 'Ç', ntilde: 'ñ', Ntilde: 'Ñ', nacute: 'ń', Nacute: 'Ń',
            scaron: 'š', Scaron: 'Š', ccaron: 'č', Ccaron: 'Č', rcaron: 'ř', Rcaron: 'Ř', zcaron: 'ž', Zcaron: 'Ž',
            oslash: 'ø', Oslash: 'Ø', aelig: 'æ', AElig: 'Æ', szlig: 'ß',
            check: '✔', cross: '✘'
        };
        return text
            .replace(/&([a-zA-Z]+);/g, (match, name) => named[name] !== undefined ? named[name] : match)
            .replace(/&#(\d+);/g, (match, num) => {
                try { return String.fromCodePoint(Number(num)); } catch(e) { return match; }
            })
            .replace(/&#x([0-9a-fA-F]+);/g, (match, hex) => {
                try { return String.fromCodePoint(parseInt(hex, 16)); } catch(e) { return match; }
            });
}


/**
 * HTML to Markdown Converter for TEP-GNSS Site
 * Converts the built static HTML site into a clean markdown document
 */

class HTMLToMarkdownConverter {
    constructor() {
        this.output = '';
        this.currentSection = '';
    }

    /**
     * Convert HTML string to markdown with proper academic formatting
     */
    htmlToMarkdown(html) {
        // Remove script tags and their content
        html = html.replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, '');
        
        // Remove style tags and their content
        html = html.replace(/<style\b[^<]*(?:(?!<\/style>)<[^<]*)*<\/style>/gi, '');
        
        // Remove comments
        html = html.replace(/<!--[\s\S]*?-->/g, '');
        
        // Preserve MathJax expressions before processing
        const mathExpressions = [];
        html = html.replace(/<span[^>]*class=["'][^"']*MathJax[^"']*["'][^>]*>.*?<\/span>/gi, (match) => {
            mathExpressions.push(match);
            return `__MATH_EXPRESSION_${mathExpressions.length - 1}__`;
        });
        
        // Convert manuscript sections to proper markdown structure FIRST
        html = html.replace(/<div[^>]*class=["'][^"']*manuscript-section[^"']*["'][^>]*data-section=["']([^"']*)["'][^>]*>/gi, '\n\n## $1\n\n');
        
        // Convert headers
        html = html.replace(/<h([1-6])[^>]*>([\s\S]*?)<\/h\1>/gi, (match, level, content) => {
            const heading = content.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
            return `\n${'#'.repeat(Number(level))} ${heading}\n\n`;
        });
        
        // Convert paragraphs
        html = html.replace(/<p\b[^>]*>(.*?)<\/p>/gi, '$1\n\n');
        
        // Convert strong/bold
        html = html.replace(/<(strong|b)[^>]*>(.*?)<\/(strong|b)>/gi, '**$2**');
        
        // Convert emphasis/italic
        html = html.replace(/<(em|i)[^>]*>(.*?)<\/(em|i)>/gi, '*$2*');
        
        // Convert links
        html = html.replace(/<a[^>]*href=["']([^"']*)["'][^>]*>(.*?)<\/a>/gi, '[$2]($1)');
        
        // Convert lists
        html = html.replace(/<ul[^>]*>/gi, '\n');
        html = html.replace(/<\/ul>/gi, '\n');
        html = html.replace(/<ol[^>]*>/gi, '\n');
        html = html.replace(/<\/ol>/gi, '\n');
        html = html.replace(/<li[^>]*>(.*?)<\/li>/gi, '- $1\n');
        
        // Convert blockquotes
        html = html.replace(/<blockquote[^>]*>(.*?)<\/blockquote>/gi, '\n> $1\n\n');
        
        // Convert code blocks
        html = html.replace(/<pre[^>]*>\s*<code[^>]*>([\s\S]*?)<\/code>\s*<\/pre>/gi, '\n```\n$1\n```\n\n');
        html = html.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, '\n```\n$1\n```\n\n');
        html = html.replace(/<code[^>]*>(.*?)<\/code>/gi, '`$1`');
        
        // Convert line breaks
        html = html.replace(/<br\s*\/?>/gi, '\n');
        
        // Convert horizontal rules
        html = html.replace(/<hr\s*\/?>/gi, '\n---\n\n');
        
        // Convert divs with special classes to markdown equivalents
        html = html.replace(/<div[^>]*class=["'][^"']*abstract[^"']*["'][^>]*>/gi, '');
        html = html.replace(/<div[^>]*class=["'][^"']*theorem[^"']*["'][^>]*>/gi, '\n**Theorem:**\n');
        html = html.replace(/<div[^>]*class=["'][^"']*principle[^"']*["'][^>]*>/gi, '\n**Principle:**\n');
        html = html.replace(/<div[^>]*class=["'][^"']*proof[^"']*["'][^>]*>/gi, '\n*Proof:*\n');
        html = html.replace(/<div[^>]*class=["'][^"']*experimental-section[^"']*["'][^>]*>/gi, '\n**Experimental Section:**\n');
        html = html.replace(/<div[^>]*class=["'][^"']*critical-analysis[^"']*["'][^>]*>/gi, '\n**Critical Analysis:**\n');
        html = html.replace(/<div[^>]*class=["'][^"']*significance[^"']*["'][^>]*>/gi, '\n**Significance:**\n');
        
        // Handle abstract section specially - remove the h2 Abstract header since we already have the section header
        html = html.replace(/## Abstract\s*\n\s*<h2>Abstract<\/h2>/gi, '## Abstract\n\n');
        
        // Convert tables
        html = html.replace(/<table[^>]*>(.*?)<\/table>/gis, (match) => {
            return this.convertTable(match);
        });
        
        // Remove remaining HTML tags
        // Preserve sub/sup tags before generic stripping
        const subTags = [];
        html = html.replace(/<sub>(.*?)<\/sub>/gi, (match, inner) => {
            subTags.push(inner);
            return `__SUB_${subTags.length - 1}__`;
        });
        const supTags = [];
        html = html.replace(/<sup>(.*?)<\/sup>/gi, (match, inner) => {
            supTags.push(inner);
            return `__SUP_${supTags.length - 1}__`;
        });

        html = html.replace(/<[^>]+>/g, '');
        
        // Restore MathJax expressions
        mathExpressions.forEach((expr, index) => {
            html = html.replace(`__MATH_EXPRESSION_${index}__`, () => expr);
        });

        // Restore sub/sup tags
        subTags.forEach((inner, index) => {
            html = html.replace(`__SUB_${index}__`, () => `<sub>${inner}</sub>`);
        });
        supTags.forEach((inner, index) => {
            html = html.replace(`__SUP_${index}__`, () => `<sup>${inner}</sup>`);
        });
        
        // Decode HTML entities
        html = html.replace(/&amp;/g, '&');
        html = html.replace(/&lt;/g, '<');
        html = html.replace(/&gt;/g, '>');
        html = html.replace(/&quot;/g, '"');
        html = html.replace(/&#39;/g, "'");
        html = html.replace(/&nbsp;/g, ' ');
        html = html.replace(/&times;/g, '×');
        html = html.replace(/&minus;/g, '−');
        html = html.replace(/&plusmn;/g, '±');
        html = html.replace(/&sup2;/g, '²');
        html = html.replace(/&sup3;/g, '³');
        html = html.replace(/&sup1;/g, '¹');
        html = html.replace(/&deg;/g, '°');
        
        // Clean up whitespace
        html = html.replace(/\n\s*\n\s*\n/g, '\n\n');
        html = html.replace(/^\s+|\s+$/g, '');
        
        // Remove duplicate headers (same header appearing consecutively)
        html = html.replace(/(##\s+[^\n]+)\n+\1/g, '$1');
        
        // Clean up any remaining formatting issues
        html = html.replace(/\n{3,}/g, '\n\n');
        
        return html;
    }

    /**
     * Convert HTML table to markdown table
     */
    convertTable(tableHtml) {
        const rows = [];
        const rowMatches = tableHtml.match(/<tr[^>]*>(.*?)<\/tr>/gis);
        
        if (!rowMatches) return '';
        
        rowMatches.forEach((row, index) => {
            const cells = row.match(/<t[dh][^>]*>(.*?)<\/t[dh]>/gis);
            if (cells) {
                const cellTexts = cells.map(cell => 
                    cell.replace(/<[^>]+>/g, '').trim()
                );
                rows.push(cellTexts);
            }
        });
        
        if (rows.length === 0) return '';
        
        // Create markdown table
        let markdown = '\n';
        rows.forEach((row, index) => {
            markdown += '| ' + row.join(' | ') + ' |\n';
            if (index === 0) {
                // Add separator row
                markdown += '|' + row.map(() => ' --- ').join('|') + '|\n';
            }
        });
        markdown += '\n';
        
        return markdown;
    }

    /**
     * Extract title and metadata from HTML
     */
    extractMetadata(html) {
        const titleMatch = html.match(/<title[^>]*>(.*?)<\/title>/i);
        const title = titleMatch ? titleMatch[1] : 'Global Time Echoes: Distance-Structured Correlations in GNSS Clocks';
        
        const authorMatch = html.match(/<meta[^>]*name=["']author["'][^>]*content=["']([^"']*)["']/i);
        const author = authorMatch ? authorMatch[1] : 'Matthew Lukin Smawfield';
        
        const versionMatch = html.match(/<div[^>]*class=["'][^"']*version[^"']*["'][^>]*>(.*?)<\/div>/i);
        const version = versionMatch ? versionMatch[1]
            .replace(/<[^>]+>/g, '')
            .replace(/^Version:\s*/i, '')
            .trim() : 'v0.28 (Jaipur)';
        
        const dateMatch = html.match(/<div[^>]*class=["'][^"']*date[^"']*["'][^>]*>(.*?)<\/div>/i);
        const date = dateMatch ? dateMatch[1].replace(/<[^>]+>/g, '').trim() : 'First published: 17 September 2025 · Last updated: 8 August 2026';
        
        const doiMatch = html.match(/DOI:\s*<a[^>]*href=["']([^"']*)["'][^>]*>(.*?)<\/a>/i);
        const doi = doiMatch ? doiMatch[2] : '10.5281/zenodo.17127229';
        
        return { title, author, version, date, doi };
    }

    /**
     * Extract main content from HTML - FIXED VERSION
     */
    extractMainContent(html) {
        // Find the manuscript-content div and extract everything until the closing main tag
        const startMatch = html.match(/<div[^>]*id=["']manuscript-content["'][^>]*>/i);
        if (!startMatch) {
            throw new Error('Could not find manuscript-content div');
        }
        
        const startIndex = startMatch.index + startMatch[0].length;
        
        // Find the closing main tag
        const endMatch = html.match(/<\/main>/i);
        if (!endMatch) {
            throw new Error('Could not find closing main tag');
        }
        
        const endIndex = endMatch.index;
        
        // Extract the content between these points
        const content = html.substring(startIndex, endIndex);
        
        return content;
    }

    /**
     * Get version info from VERSION.json for filename generation
     */
    getVersionInfo() {
        try {
            const versionPath = path.join(__dirname, '..', 'VERSION.json');
            if (fs.existsSync(versionPath)) {
                const versionData = JSON.parse(fs.readFileSync(versionPath, 'utf8'));
                return {
                    version: versionData.version || '0.24',
                    codename: versionData.codename || 'Jaipur'
                };
            }
        } catch (e) {
            console.warn('⚠️  Could not read VERSION.json, using defaults');
        }
        return { version: '0.24', codename: 'Jaipur' };
    }

    /**
     * Generate markdown filename based on version info
     */
    generateMarkdownFilename() {
        const { version, codename } = this.getVersionInfo();
        return `B1-TEP-GNSS-v${version}-${codename}.md`;
    }

    /**
     * Convert the built HTML site to markdown
     */
    async convertSiteToMarkdown() {
        console.log('🔄 Converting HTML site to markdown...');
        
        try {
            // Read the built HTML file
            const htmlPath = path.join(__dirname, 'dist', 'index.html');
            if (!fs.existsSync(htmlPath)) {
                throw new Error('Built HTML file not found. Please run "npm run build" first.');
            }
            
            const html = fs.readFileSync(htmlPath, 'utf8');
            
            // Extract metadata
            const metadata = this.extractMetadata(html);
            
            // Extract main content
            const mainContent = this.extractMainContent(html);
            
            // Convert to markdown
            const markdownContent = decodeEntities(this.htmlToMarkdown(mainContent));
            
            // Build the complete markdown document
            const markdown = this.buildMarkdownDocument(metadata, markdownContent);
            
            // Generate dynamic filename based on version
            const filename = this.generateMarkdownFilename();
            const outputPath = path.join(__dirname, '..', filename);
            fs.writeFileSync(outputPath, markdown, 'utf8');

            // Keep the shared collection archive (../manuscripts/) in sync
            try {
                const sharedArchiveDir = path.join(__dirname, '..', '..', 'manuscripts');
                if (fs.existsSync(sharedArchiveDir)) {
                    const archiveName = path.basename(outputPath);
                    const paperPrefix = archiveName.split('-')[0];
                    for (const staleFile of fs.readdirSync(sharedArchiveDir)) {
                        if (staleFile !== archiveName && staleFile.endsWith('.md') && staleFile.startsWith(`${paperPrefix}-TEP`)) {
                            fs.rmSync(path.join(sharedArchiveDir, staleFile));
                        }
                    }
                    fs.copyFileSync(outputPath, path.join(sharedArchiveDir, archiveName));
                    console.log(`📄 Copied to shared archive: manuscripts/${archiveName}`);
                }
            } catch (archiveError) {
                console.warn(`⚠️  Could not update shared manuscripts archive: ${archiveError.message}`);
            }
            
            console.log('✅ Markdown conversion complete!');
            console.log(`📄 Output: ${outputPath}`);
            console.log(`📊 Document: ${metadata.title}`);
            console.log(`👤 Author: ${metadata.author}`);
            console.log(`📅 Version: ${metadata.version}`);
            
            return outputPath;
            
        } catch (error) {
            console.error('❌ Markdown conversion failed:', error.message);
            process.exit(1);
        }
    }

    /**
     * Build the complete markdown document with metadata
     */
    buildMarkdownDocument(metadata, content) {
        // Clean up the title to remove the author part
        const cleanTitle = metadata.title.replace(' | Matthew Lukin Smawfield', '');
        
        // Clean up content - remove leading indentation from paragraphs
        let inFence = false;
        const cleanedContent = content
            .split('\n')
            .map((line) => {  // Remove leading whitespace from each line (outside code fences)
                if (line.trimStart().startsWith('```')) inFence = !inFence;
                return inFence ? line : line.replace(/^[ \t]+/, '');
            })
            .join('\n')
            .replace(/\n{3,}/g, '\n\n');  // Collapse multiple blank lines to double newline
        
        return `# ${cleanTitle}
**${metadata.author}**
Version: ${metadata.version}
${metadata.date}
DOI: ${metadata.doi}

---

${cleanedContent}

---

*This document was automatically generated from the TEP-GNSS research site. For the interactive version with figures and enhanced formatting, visit: https://mlsmawfield.com/tep/gnss-i/*

*Source code and data available at: https://github.com/matthewsmawfield/TEP-GNSS*
`;
    }
}

// Main execution
async function main() {
    const converter = new HTMLToMarkdownConverter();
    await converter.convertSiteToMarkdown();
}

// Run if called directly
if (require.main === module) {
    main();
}

module.exports = { HTMLToMarkdownConverter };