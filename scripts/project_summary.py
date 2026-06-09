from manim import *

class ProjectSummary(Scene):
    def construct(self):
        # Title
        title = Text("Neural Network from Scratch", font_size=48, color=BLUE)
        self.play(Write(title))
        self.wait(1)
        self.play(title.animate.to_edge(UP))

        # Built with
        tech_text = Text("Built entirely with Python & NumPy", font_size=32)
        tech_text.next_to(title, DOWN)
        self.play(FadeIn(tech_text, shift=DOWN))
        self.wait(2)
        self.play(FadeOut(tech_text))

        # Architecture Overview
        arch_title = Text("Architecture", font_size=36, color=YELLOW)
        arch_title.next_to(title, DOWN, buff=0.5)
        self.play(Write(arch_title))
        
        # Simple Network
        input_layer = VGroup(*[Circle(radius=0.2, color=WHITE, fill_opacity=1) for _ in range(4)]).arrange(DOWN, buff=0.2)
        hidden_layer = VGroup(*[Circle(radius=0.2, color=GREEN, fill_opacity=1) for _ in range(5)]).arrange(DOWN, buff=0.2)
        output_layer = VGroup(*[Circle(radius=0.2, color=RED, fill_opacity=1) for _ in range(3)]).arrange(DOWN, buff=0.2)
        
        network = VGroup(input_layer, hidden_layer, output_layer).arrange(RIGHT, buff=2)
        network.next_to(arch_title, DOWN, buff=0.5)

        # Draw connections
        connections = VGroup()
        for i_node in input_layer:
            for h_node in hidden_layer:
                connections.add(Line(i_node.get_center(), h_node.get_center(), stroke_width=1, color=GRAY))
        for h_node in hidden_layer:
            for o_node in output_layer:
                connections.add(Line(h_node.get_center(), o_node.get_center(), stroke_width=1, color=GRAY))

        self.play(Create(input_layer))
        self.play(Create(connections[:20]), Create(hidden_layer))
        self.play(Create(connections[20:]), Create(output_layer))
        self.wait(1)

        # Labels
        input_label = Text("Input", font_size=24).next_to(input_layer, DOWN)
        hidden_label = Text("Hidden (ReLU)", font_size=24).next_to(hidden_layer, DOWN)
        output_label = Text("Output (Softmax)", font_size=24).next_to(output_layer, DOWN)
        
        self.play(Write(input_label), Write(hidden_label), Write(output_label))
        self.wait(2)

        self.play(
            FadeOut(network), FadeOut(connections),
            FadeOut(input_label), FadeOut(hidden_label), FadeOut(output_label),
            FadeOut(arch_title)
        )

        # Training Process
        train_title = Text("Training Pipeline", font_size=36, color=YELLOW)
        train_title.next_to(title, DOWN, buff=0.5)
        self.play(Write(train_title))

        steps = VGroup(
            Text("1. Forward Pass", font_size=28),
            Text("2. Loss (CrossEntropy)", font_size=28),
            Text("3. Backward Pass", font_size=28),
            Text("4. Optimize (Adam)", font_size=28)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.5).next_to(train_title, DOWN, buff=0.5)

        for step in steps:
            self.play(FadeIn(step, shift=RIGHT))
            self.wait(0.5)
        
        self.wait(1)
        self.play(FadeOut(steps), FadeOut(train_title))

        # Conclusion
        conclusion = Text("Ready to predict Fashion MNIST!", font_size=36, color=GREEN)
        self.play(Write(conclusion))
        self.wait(2)
        
        self.play(FadeOut(conclusion), FadeOut(title))
        self.wait(1)
