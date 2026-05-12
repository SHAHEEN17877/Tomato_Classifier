from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import check_password_hash, generate_password_hash
from auth.models import db, User
import os
from .forms import UpdateProfileForm
from werkzeug.utils import secure_filename





auth = Blueprint('auth', __name__)

@auth.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get("email")
        password = request.form.get("password")
        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for("dashboard"))

        flash("Invalid credentials", "danger")
        return redirect(url_for("auth.login"))

    return render_template("login.html")

@auth.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form.get('email')
        username = request.form.get('username')
        password = request.form.get('password')

        if User.query.filter_by(email=email).first():
            flash("Email already registered", "warning")
            return redirect(url_for("auth.register"))

        # Hash password and create user
        from werkzeug.security import generate_password_hash
        hashed_pw = generate_password_hash(password)
        new_user = User(email=email, username=username, password=hashed_pw, role="user")
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html")

@auth.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for("auth.login"))


@auth.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    form = UpdateProfileForm()

    if form.validate_on_submit():
        current_user.username = form.username.data
        current_user.email = form.email.data

        if form.profile_picture.data:
            pic = form.profile_picture.data
            filename = secure_filename(pic.filename)
            pic_path = os.path.join('static', 'profile_pics', filename)
            pic.save(pic_path)
            current_user.profile_picture = filename

        db.session.commit()
        flash("Profile updated!", "success")
        return redirect(url_for('auth.profile'))

    form.username.data = current_user.username
    form.email.data = current_user.email

    profile_img_url = url_for('static', filename='profile_pics/' + current_user.profile_picture) if current_user.profile_picture else None

    return render_template("profile.html", form=form, user=current_user, profile_img=profile_img_url)